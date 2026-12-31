//! The progress of the images that one group of requests makes.
//!
//! One turn per fixed group. HTTP writers never run on the device owner.
use super::*;
use crate::engine::qwen_image::ImageJob;
use std::sync::Condvar;

#[derive(Default, Clone)]
pub(super) struct Slots(Arc<Mutex<BTreeMap<usize, String>>>);
pub(super) struct Slot {
    slots: Slots,
    lane: usize,
    run: String,
    model: String,
    total: usize,
}
impl Slots {
    pub(super) fn json(&self) -> String {
        format!(
            "[{}]",
            self.0
                .lock()
                .unwrap()
                .values()
                .cloned()
                .collect::<Vec<_>>()
                .join(",")
        )
    }
    pub(super) fn start(&self, lane: usize, run: &str, model: &str, total: usize) -> Slot {
        let slot = Slot {
            slots: self.clone(),
            lane,
            run: run.into(),
            model: model.into(),
            total,
        };
        slot.publish(0);
        slot
    }
}
impl Slot {
    pub(super) fn publish(&self, step: usize) {
        let line = format!(
            r#"{{"id":{},"run":{},"model":{},"step":{step},"steps":{}}}"#,
            self.lane,
            quote_json(&self.run),
            quote_json(&self.model),
            self.total
        );
        self.slots.0.lock().unwrap().insert(self.lane, line);
    }
}
// The owner drops the slot before relinquishing the turn, independently
// of any progress events still in transit to a slow client.
impl Drop for Slot {
    fn drop(&mut self) {
        self.slots.0.lock().unwrap().remove(&self.lane);
    }
}

enum Event {
    Full,
    Invalid(String),
    Start(usize),
    Step(usize),
    End(Result<Vec<u8>, String>),
}

// TODO(proof #1217): the validated schedule bounds one Start, one event per streamed step and one End.
// Even a complete Turbo run may finish before the writer is scheduled.
fn response_channel(
    stream: bool,
    total: usize,
) -> (mpsc::SyncSender<Event>, mpsc::Receiver<Event>) {
    mpsc::sync_channel(2 + if stream { total } else { 0 })
}

struct Ticket {
    input: Input,
    cancel: Cancel,
    stop: Arc<Stop>,
    events: mpsc::SyncSender<Event>,
}

#[derive(Default)]
struct Group {
    sealed: bool,
    tickets: Vec<Ticket>,
}
#[derive(Default)]
pub(super) struct Pending {
    by_alias: Mutex<BTreeMap<String, Group>>,
    changed: Condvar,
}
impl Pending {
    #[cfg(test)]
    pub(in crate::server) fn waiting(&self, id: &str) -> usize {
        self.by_alias
            .lock()
            .unwrap()
            .get(id)
            .map_or(0, |g| g.tickets.len())
    }

    // TODO(proof #1217): at most one waiting group per alias, with one driver and at most the configured slot count.
    fn join(&self, id: &str, limit: usize, ticket: Ticket) -> Option<bool> {
        let mut map = self.by_alias.lock().unwrap();
        let group = map.entry(id.into()).or_default();
        if group.sealed || group.tickets.len() >= limit {
            return None;
        }
        let drive = crate::core::lanes::session_starts(!group.tickets.is_empty());
        group.tickets.push(ticket);
        self.changed.notify_all();
        Some(drive)
    }
    fn gone(&self, id: &str) -> bool {
        let mut map = self.by_alias.lock().unwrap();
        let group = map.get_mut(id).unwrap();
        group.sealed |= group.tickets.iter().all(|t| (t.cancel)());
        group.sealed
    }
    fn take(&self, id: &str, limit: usize, wait: Duration) -> Vec<Ticket> {
        let (mut map, _) = self
            .changed
            .wait_timeout_while(self.by_alias.lock().unwrap(), wait, |map| {
                !map[id].sealed && map[id].tickets.len() < limit
            })
            .unwrap();
        map.remove(id).unwrap().tickets
    }
}

fn all_gone(clients: Vec<Cancel>) -> Cancel {
    Arc::new(move || clients.iter().all(|gone| gone()))
}

impl Service {
    pub(super) fn render_lanes(
        &self,
        app: Option<&AppState>,
        id: &str,
        m: &Model,
        input: Input,
        io: &mut Conn,
    ) {
        // A bad schedule must not occupy a waiting lane or take the turn.
        let total = match m.validate(&input.request) {
            Ok(n) => n,
            Err(e) => return write_error(io, 400, "invalid_request_error", &e),
        };
        let stream = input.stream;
        let stop = Arc::new(Stop::new(crate::signals::term_requested));
        let (events, rx) = response_channel(stream, total);
        let Some(drive) = self.pending.join(
            id,
            m.lanes,
            Ticket {
                input,
                cancel: owner_cancel(&stop),
                stop: stop.clone(),
                events,
            },
        ) else {
            return write_error(io, 503, "server_error", "image lanes full");
        };
        let _ = io.set_write_timeout(Some(Duration::from_secs(30)));
        thread::scope(|scope| {
            if drive {
                let driver = crate::threads::spawn_scoped_os(
                    thread::Builder::new().name("image-group".into()),
                    scope,
                    move || {
                        if let Err(e) = self.drive(app, id, m) {
                            eprintln!("[images] {e}")
                        }
                    },
                );
                if driver.is_err() {
                    // Closing all senders releases the waiting HTTP threads.
                    self.pending.take(id, m.lanes, Duration::ZERO);
                }
            }
            receive(io, stream, rx, &stop);
        });
    }

    fn drive(&self, app: Option<&AppState>, id: &str, m: &Model) -> Result<(), String> {
        let start = Instant::now();
        let turn = self.turn(app, || self.pending.gone(id));
        let wait = Duration::from_millis(12).saturating_sub(start.elapsed());
        let group = self.pending.take(id, m.lanes, wait);
        let _turn = turn.ok_or("image owner unavailable")?;
        let mut jobs = vec![];
        for Ticket {
            input,
            cancel,
            stop,
            events,
        } in group
        {
            if cancel() {
                continue;
            }
            let stream = input.stream;
            let (request, prepared, total) = match Self::prepare(m, input) {
                Ok(v) => v,
                Err(e) => {
                    let _ = events.try_send(Event::Invalid(e));
                    continue;
                }
            };
            if cancel() {
                continue;
            }
            if let Err(e) = m.admit_lane(&jobs, &prepared) {
                eprintln!("[images] {e}");
                let _ = events.try_send(Event::Full);
                continue;
            }
            let run = crate::observatory::new_id();
            let slot = self.slot.start(jobs.len(), &run, id, total);
            let ending = Arc::new(Ending::new(&run, id, &request, total, stop.clone()));
            let steps = ending.clone();
            let alias = id.to_owned();
            let precision = m.precision();
            let tx = events.clone();
            let progress = Box::new(move |step, sample: Option<Observation>| {
                if let Some(sample) = sample {
                    crate::observatory::publish(sample.record(&run, &alias, precision, step)?)?;
                }
                slot.publish(step);
                steps.step(step);
                if stream {
                    tx.try_send(Event::Step(step)).map_err(|_| {
                        stop.give_up();
                        "image stream unavailable".to_string()
                    })?;
                }
                Ok(())
            });
            if events.try_send(Event::Start(total)).is_err() {
                continue;
            }
            jobs.push(ImageJob {
                request,
                prepared,
                cancel,
                progress,
                done: Box::new(move |result| {
                    ending.log(&result);
                    let _ = events.try_send(Event::End(result));
                }),
            });
        }
        if jobs.is_empty() {
            return Ok(());
        }
        let gone = all_gone(jobs.iter().map(|j| j.cancel.clone()).collect());
        self.execute(app, id, &gone, move |worker| {
            let (complete, rx) = mpsc::sync_channel(0);
            worker
                .jobs
                .send(Job::Batch(jobs, complete))
                .map_err(|_| "image worker lost")?;
            rx.recv().map_err(|_| "image owner lost")?
        })
    }
}

/// The owner learns from the HTTP thread that a client left, and never touches its connection.
fn owner_cancel(stop: &Arc<Stop>) -> Cancel {
    let stop = stop.clone();
    Arc::new(move || stop.asked(|| false))
}

fn receive(io: &mut Conn, stream: bool, rx: mpsc::Receiver<Event>, stop: &Stop) {
    deliver(io, stream, &rx);
    // Before the receiver goes, because the owner may notice that first.
    stop.asked(|| io.peer_closed());
    stop.give_up();
}

fn deliver(io: &mut Conn, stream: bool, rx: &mpsc::Receiver<Event>) {
    let mut steps = None;
    // Poll on the HTTP thread. The owner must never wait for a TLS
    // stream lock held by a slow progress write.
    while !io.peer_closed() {
        let event = match rx.recv_timeout(super::super::conn::CLIENT_CHECK) {
            Ok(event) => event,
            Err(mpsc::RecvTimeoutError::Timeout) => continue,
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        };
        match event {
            Event::Full => {
                return write_error(io, 503, "server_error", "insufficient image lane memory")
            }
            Event::Invalid(e) => return write_error(io, 400, "invalid_request_error", &e),
            Event::Start(n) => {
                if stream && write_sse_headers(io).is_err() {
                    return;
                }
                steps = Some(n);
            }
            Event::Step(i) => {
                if Service::progress(io, i, steps.unwrap()).is_err() {
                    return;
                }
            }
            Event::End(result) => return Service::reply(io, stream, result),
        }
    }
    if io.peer_closed() {
        return;
    }
    if steps.is_none() {
        return write_error(io, 503, "server_error", "image owner unavailable");
    }
    Service::reply(io, stream, Err("image owner stopped or stream full".into()))
}

#[test]
fn qwen_image_groups_are_bounded_and_alias_local() {
    let pending = Pending::default();
    let ticket = |gone: bool| Ticket {
        input: parse(false, "", br#"{"prompt":"red"}"#).unwrap(),
        cancel: Arc::new(move || gone),
        stop: Arc::new(Stop::new(|| false)),
        events: mpsc::sync_channel(1).0,
    };
    assert_eq!(pending.join("base", 2, ticket(true)), Some(true));
    assert_eq!(pending.join("turbo", 2, ticket(true)), Some(true));
    assert_eq!(pending.join("base", 2, ticket(false)), Some(false));
    assert_eq!(pending.join("base", 2, ticket(false)), None);
    assert!(!pending.gone("base"));
    assert!(pending.gone("turbo"));
    assert_eq!(pending.join("turbo", 2, ticket(false)), None);
    assert_eq!(pending.take("turbo", 2, Duration::ZERO).len(), 1);
    let batch = pending.take("base", 2, Duration::ZERO);
    assert_eq!(batch.len(), 2);
    assert!(!all_gone(batch.into_iter().map(|t| t.cancel).collect())());
    assert_eq!(pending.join("base", 2, ticket(false)), Some(true));
}

#[test]
fn qwen_image_slot_progress_and_cleanup_are_independent() {
    let slots = Slots::default();
    let a = slots.start(0, "a", "quick", 8);
    let b = slots.start(1, "b", "quick", 8);
    b.publish(3);
    assert_eq!(
        parse_json_bytes(slots.json().as_bytes())
            .unwrap()
            .as_array()
            .unwrap()
            .len(),
        2
    );
    drop(a);
    assert_eq!(
        slots.json(),
        r#"[{"id":1,"run":"b","model":"quick","step":3,"steps":8}]"#
    );
    drop(b);
    assert_eq!(slots.json(), "[]");
}

#[test]
fn qwen_image_replies_never_cross_or_depend_on_a_stalled_stream() {
    let (a, stalled) = mpsc::sync_channel(1);
    let (b, healthy) = mpsc::sync_channel(4);
    a.try_send(Event::Start(40)).unwrap();
    assert!(a.try_send(Event::Step(1)).is_err());
    drop(a);
    b.try_send(Event::Start(8)).unwrap();
    b.try_send(Event::Step(1)).unwrap();
    b.try_send(Event::End(Ok(b"blue".to_vec()))).unwrap();
    let response = |stream, rx| {
        let out = Arc::new(Mutex::new(vec![]));
        receive(&mut Conn::memory(out.clone()), stream, rx, &Stop::new(|| false));
        let bytes = out.lock().unwrap().clone();
        String::from_utf8(bytes).unwrap()
    };
    let good = response(true, healthy);
    assert!(good.contains(r#""step":1,"steps":8"#));
    assert!(good.contains("Ymx1ZQ==") && good.contains("[DONE]"));
    let bad = response(true, stalled);
    assert!(bad.contains("image generation failed") && !bad.contains("Ymx1ZQ=="));
    let (c, rejected) = mpsc::sync_channel(1);
    c.try_send(Event::Full).unwrap();
    assert!(response(false, rejected).contains("503"));
}

/// A server side connection and its client.
#[cfg(test)]
fn connected() -> (Conn, TcpStream) {
    use std::io::Write;
    let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let mut client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
    client
        .write_all(b"POST /v1/images/generations HTTP/1.1\r\n")
        .unwrap();
    let io = Conn::open(listener.accept().unwrap().0, None, 0).unwrap();
    (io, client)
}

#[test]
fn qwen_image_disconnected_client_releases_its_receiver_while_owner_is_busy() {
    let (mut io, client) = connected();
    let (tx, rx) = mpsc::sync_channel(1);
    let (closed, wait) = mpsc::channel();
    let handler = thread::spawn(move || {
        let stop = Stop::new(|| false);
        receive(&mut io, false, rx, &stop);
        assert_eq!(stop.outcome(Err(READER_GONE)), "client-cancelled");
        closed.send(()).unwrap();
    });
    drop(client);
    wait.recv_timeout(Duration::from_secs(5)).unwrap();
    assert!(matches!(
        tx.try_send(Event::Start(8)),
        Err(mpsc::TrySendError::Disconnected(_))
    ));
    handler.join().unwrap();
}

/// The owner sees the shutdown, and the client closes its connection while the owner still cleans
/// up. Both orders on real connections, and the same two for the owner of a single lane, which
/// looks at the connection itself.
#[test]
fn qwen_image_shutdown_and_disconnect_keep_the_reason_that_came_first() {
    static DOWN: AtomicBool = AtomicBool::new(false);
    fn down() -> bool {
        DOWN.load(Ordering::Acquire)
    }
    let request = parse(false, "", br#"{"prompt":"red","size":"256x256","seed":5}"#)
        .unwrap()
        .request;
    let cancelled = Err("image request cancelled".to_string());
    for single in [false, true] {
        for shutdown_first in [true, false] {
            DOWN.store(false, Ordering::Release);
            let stop = Arc::new(Stop::new(down));
            let ending = Ending::new("r", "quick", &request, 8, stop.clone());
            ending.step(3);
            let (mut io, client) = connected();
            let watch = io.try_clone().unwrap();
            let shared = owner_cancel(&stop);
            let owner = || {
                if single {
                    stop.asked(|| watch.peer_closed())
                } else {
                    shared()
                }
            };
            let (_events, rx) = mpsc::sync_channel(1);
            // The HTTP thread returns once it saw the client leave.
            let leave = move |client: TcpStream, stop: &Stop| {
                drop(client);
                let until = Instant::now() + Duration::from_secs(5);
                while !io.peer_closed() {
                    assert!(Instant::now() < until);
                    thread::yield_now();
                }
                if !single {
                    receive(&mut io, true, rx, stop);
                }
            };
            assert!(!owner());
            if shutdown_first {
                DOWN.store(true, Ordering::Release);
                assert!(owner());
                leave(client, &stop);
            } else {
                leave(client, &stop);
                assert!(owner());
                DOWN.store(true, Ordering::Release);
            }
            assert!(owner());
            let why = if shutdown_first { "shutdown" } else { "client-cancelled" };
            assert_eq!(
                ending.line(&cancelled),
                format!("image request run=r model=\"quick\" size=256x256 seed=5 steps=3/8 ended={why}")
            );
        }
    }
}

#[test]
fn qwen_image_completion_fits_before_the_first_read() {
    for (stream, total) in [(true, 8), (true, 200), (false, 40)] {
        let (events, rx) = response_channel(stream, total);
        events.try_send(Event::Start(total)).unwrap();
        if stream {
            for i in 1..=total {
                events.try_send(Event::Step(i)).unwrap();
            }
        }
        events.try_send(Event::End(Ok(vec![42]))).unwrap();
        assert!(matches!(
            events.try_send(Event::Step(0)),
            Err(mpsc::TrySendError::Full(_))
        ));
        drop(events);
        assert!(matches!(rx.into_iter().last(), Some(Event::End(Ok(png))) if png == [42]));
    }
}
