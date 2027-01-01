//! HTTP to scheduler and worker sockets. Every pixel fingerprint affects the
//! simulated trunk digest on every stage, including after cache restoration.
use super::nemochonk_insight_tests::{in_interleave_child, load, service, CHAT};
use super::*;
use crate::engine::nemochonk::spec::tests::*;

pub(super) fn body(urls: &[String], text: &str, stream: bool, count: usize, k: usize) -> String {
    let images = urls
        .iter()
        .map(|url| format!(r#"{{"type":"image_url","image_url":{{"url":"{url}"}}}},"#))
        .collect::<String>();
    format!(
        r#"{{"model":"short","messages":[{{"role":"user","content":[{images}{{"type":"text","text":"{text}"}}]}}],
        "temperature":0,"reasoning_effort":"low","max_tokens":{count},"cache_prompt":true,"gaudium_method":"{k}","stream":{stream}}}"#
    )
}

fn reply(h: &Harness, urls: &[String], text: &str, k: usize) -> (String, u64) {
    let (status, body) = h.post(CHAT, &body(urls, text, false, 16, k));
    assert_eq!(status, 200, "{body}");
    let value = json::parse_json(&body).unwrap();
    let content = s(&value, &["choices", "0", "message", "content"]);
    assert_eq!(content.len(), 16, "{body}");
    (
        content.to_owned(),
        at(&value, &["usage", "prompt_tokens_details", "cached_tokens"])
            .as_u64()
            .unwrap_or(0),
    )
}

fn finish(mut socket: std::net::TcpStream, mut raw: Vec<u8>, n: usize) -> String {
    socket.read_to_end(&mut raw).unwrap();
    let (status, _, body) = split_response(&raw);
    assert_eq!(status, 200, "{body}");
    let result = collect_chat_stream(&body);
    assert!(
        result.done && result.content.len() == n,
        "{}",
        &body[..body.len().min(600)]
    );
    result.content
}

fn exercise(ranks: usize, lanes: usize) {
    let params = if ranks == 1 {
        NANO_PARAMS
    } else {
        FLASH_PARAMS
    };
    let dir = super::nemochonk::checkpoint(params);
    let mut h = service(ranks, &dir.0);
    let st = Arc::get_mut(&mut h.state).unwrap();
    let m = &mut st.models[0];
    m.lanes = lanes;
    m.ctx_budget.slots = lanes as u64;
    m.ctx_budget.total = lanes as u64 * m.max_ctx;
    let own = &mut st.cfg.per_model[0].1;
    own.parallel = Some(lanes as u64);
    own.max_ctx = Some(m.ctx_budget.total);
    own.vision_patches = Some(64);
    own.own_mtp = true;
    st.cfg.vision = true;
    st.cfg.vision_max_tokens = 16;
    let mut serve = vision_serve_of(&st.cfg, &m.id, &dir.0, m.max_ctx)
        .unwrap()
        .unwrap();
    assert_eq!((serve.max_patches, serve.max_tokens), (64, 16));
    serve.limits = crate::core::vision::MediaLimits {
        max_items: 4,
        max_pixels: 4096,
        max_bytes: 16384,
        ..Default::default()
    };
    m.vision = Some(serve);
    assert!(vision_serve_of(&st.cfg, "long", &dir.0, m.max_ctx)
        .unwrap()
        .is_none());
    let trace = load(&h, 0);
    let images: Vec<_> = (0..4).map(|k| image_url(56, 56, k)).collect();
    let prompt = "q".repeat(2100);
    let (baseline, cached) = reply(&h, &images, &prompt, 0);
    assert_eq!(cached, 0);
    let mut enc = trace.encoded();
    enc.sort_by_key(|p| p.0);
    assert_eq!(
        enc.iter().map(|p| p.0).collect::<Vec<_>>(),
        (0..4).map(|i| i % ranks).collect::<Vec<_>>()
    );
    let staged = trace.staged();
    assert_eq!(
        staged[0].1,
        enc.iter().flat_map(|p| [p.1; 4]).collect::<Vec<_>>()
    );
    let (same, cached) = reply(&h, &images, &prompt, 3);
    assert_eq!(same, baseline);
    assert!(cached >= 2048, "reused {cached}");
    assert_eq!(trace.staged(), staged);
    assert_eq!(trace.encoded().len(), 4);
    assert!(trace.drafted());
    let mut reversed = images.clone();
    reversed.reverse();
    let (other, cached) = reply(&h, &reversed, &prompt, 0);
    assert_ne!(other, baseline);
    assert_eq!(cached, 0);
    assert_eq!(trace.encoded().len(), 4);
    let text = reply(&h, &[], &prompt, 0).0;

    // Hold the first stream until all peers have queued, then hold the whole
    // group while the clients read. A buffered chunk can outlive its lane.
    let first = h.state.lanes.pause_streams(0, 1);
    let mut departing = send_raw(&h.state, CHAT, &body(&images, &prompt, true, 512, 3));
    read_until_count(&mut departing, &mut vec![], "\"content\"", 3);
    let first = first.recv_timeout(WAIT).unwrap();
    let mut peers = Vec::new();
    for i in 1..lanes {
        let urls = if i % 2 == 0 { &reversed[..] } else { &[] };
        let socket = send_raw(&h.state, CHAT, &body(urls, &prompt, true, 96, 3));
        peers.push((socket, vec![], if urls.is_empty() { &text } else { &other }));
    }
    wait_until("all image and text peers queued", || h.state.lanes.queued(0) == lanes - 1);
    let group = h.state.lanes.pause_streams(0, lanes as u64);
    drop(first);
    let group = group.recv_timeout(WAIT).unwrap();
    for (socket, raw, _) in &mut peers {
        read_until_count(socket, raw, "\"content\"", 2);
    }
    let view = h.state.lanes.view(0);
    assert!(view.len() == lanes && view.iter().all(|s| s.busy), "lanes {view:?}");
    drop(departing);
    drop(group);
    let replacement = send_raw(&h.state, CHAT, &body(&images, &prompt, true, 16, 3));
    assert_eq!(finish(replacement, vec![], 16), baseline);
    for (socket, raw, expected) in peers {
        assert!(finish(socket, raw, 96).starts_with(expected));
    }
    trace.check_media_overlap(ranks, lanes);
    for rank in 0..ranks {
        assert!(trace.observed_jobs(rank).is_empty());
    }
    assert_eq!(trace.encoded().len(), 4);

    if lanes == 2 {
        let before = trace.staged();
        for urls in [
            vec![image_url(96, 96, 0)], // bytes
            vec![image_url(65, 64, 0)], // canvas
            vec![images[0].clone(), image_url(65, 64, 1)],
            vec![image_url(56, 56, 1); 5],
            vec!["data:image/png;base64,!!!!".into()],
            vec![image_url(64, 64, 1); 2],
        ] {
            for stream in [true, false] {
                let (status, err) = h.post(CHAT, &body(&urls, "bad", stream, 3, 3));
                assert_eq!(status, 400, "{err}");
            }
        }
        assert_eq!(trace.staged(), before);
        assert_eq!(reply(&h, &images, &prompt, 3).0, baseline);
        let _ = load(&h, 1);
        for stream in [true, false] {
            let request = body(&images[..1], "rejected", stream, 3, 0).replace("short", "long");
            let historical = request.replace(
                r#"}]}],"#,
                r#"}]},{"role":"assistant","content":"OK"},{"role":"user","content":"Again"}],"#,
            );
            assert_ne!(request, historical);
            for req in [request, historical] {
                let (status, err) = h.post(CHAT, &req);
                assert_eq!(status, 400, "{err}");
            }
            let text = body(&[], "Still here", stream, 3, 0).replace("short", "long");
            let (status, ok) = h.post(CHAT, &text);
            assert_eq!(status, 200, "{ok}");
        }
    }
}

#[test]
fn nemochonk_http_images_share_lanes_with_text() {
    if !in_interleave_child() {
        return;
    }
    for ranks in [1, 4] {
        for lanes in 2..=8 {
            exercise(ranks, lanes);
        }
    }
}

#[test]
fn nemochonk_cli_images_match_the_pixtral_prompt_and_tower_plan() {
    use crate::vision::cli::prepare_cli_images;
    for (ranks, params) in [(1, NANO_PARAMS), (4, FLASH_PARAMS)] {
        let dir = super::nemochonk::checkpoint(params);
        let h = service(ranks, &dir.0);
        let model = &h.state.models[0];
        let rgb = dir.0.join("tiny.rgb");
        let ppm = dir.0.join("wide.ppm");
        std::fs::write(&rgb, vec![42; 28 * 28 * 3]).unwrap();
        std::fs::write(
            &ppm,
            [b"P6\n56 28\n255\n".to_vec(), vec![176; 56 * 28 * 3]].concat(),
        )
        .unwrap();
        let args = [
            (true, format!("28x28:{}", rgb.display())),
            (false, ppm.display().to_string()),
        ];
        let v = prepare_cli_images(&dir.0, &args, 0).unwrap().unwrap();
        let ids = crate::model_text::encode_mistral_one_turn_with_images(
            &model.tokenizer,
            "Compare",
            None,
            Some("low"),
            model.tekken_meta.as_ref(),
            v.images.len(),
            &v.spec.image_block,
        )
        .unwrap();
        let expanded = v.expand_prompt(&ids).unwrap();
        let positions = crate::engine::nemochonk::vision::pixtral_image_positions(
            &expanded, &v.spec, &v.images,
        )
        .unwrap();
        assert_eq!(positions.len(), 3);
        assert_eq!(v.expand_prompt(&expanded).unwrap(), expanded);
        assert!(v.expand_prompt(&[v.spec.image_token_id]).is_err());
        let mut cfg = crate::engine::EngineConfig::new(dir.0.clone(), "kernels".into());
        v.configure(&mut cfg, 0);
        assert_eq!((cfg.vision_max_patches, cfg.vision_max_tokens), (8, 3));
        assert!(prepare_cli_images(&dir.0, &args, 3).is_err());
        let count = crate::core::vision::MediaLimits::default().max_items as usize + 1;
        assert!(prepare_cli_images(&dir.0, &vec![args[0].clone(); count], 0).is_err());
    }
}
