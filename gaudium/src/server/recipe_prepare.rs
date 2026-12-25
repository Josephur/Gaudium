//! Startup and idle preparation for deferred decode recipes of the resident model.

use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use crate::engine::{DecodeRecipe, GenEngine, PreparedDecodeRecipe};
use crate::synapse::recipe_cache::RecipeCache;

use super::{AppState, Lifecycle, ServerConfig};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum RecipePreparation {
    #[default]
    OnDemand,
    Eager,
    Idle,
}

impl std::str::FromStr for RecipePreparation {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "on-demand" => Ok(Self::OnDemand),
            "eager" => Ok(Self::Eager),
            "idle" => Ok(Self::Idle),
            _ => Err(format!(
                "invalid --prepare-recipes '{value}': use on-demand, eager, or idle"
            )),
        }
    }
}

pub(super) const RECIPE_IDLE_DWELL: Duration = Duration::from_secs(3);
const RECIPE_IDLE_POLL: Duration = Duration::from_millis(200);
const RECIPE_RETRY_DELAY: Duration = Duration::from_secs(2);

pub(super) struct PendingDecodeRecipe {
    job: DecodeRecipe,
    pub(super) ready_at: Instant,
}

impl From<DecodeRecipe> for PendingDecodeRecipe {
    fn from(job: DecodeRecipe) -> Self {
        Self {
            job,
            ready_at: Instant::now(),
        }
    }
}

impl AppState {
    /// Eager runs before Ready. An interrupted or unsuccessful preparation pass leaves
    /// the ordinary loaded engine usable. Shutdown drops it while the card lock is held.
    pub(super) fn prepare_eager_recipes(
        &self,
        engine: &dyn GenEngine,
        model: &str,
        cancelled: &dyn Fn() -> bool,
        stopping: &dyn Fn() -> bool,
    ) -> Result<(), String> {
        let jobs = engine.decode_recipes();
        if !jobs.is_empty() {
            let detail = format!("preparing {} decode recipes for '{model}'", jobs.len());
            self.slot.lock().unwrap().detail = detail.clone();
            self.publish_engine_event();
            eprintln!("[server] {detail}");
        }
        let mut contended = 0;
        for job in jobs {
            let (owns, external) = self.recipe_card_facts();
            if !crate::verified::recipe_eager_continues(
                cancelled(),
                self.turn.parks.load(Ordering::SeqCst),
                owns,
                external,
                stopping(),
            ) {
                eprintln!("[server] eager recipe preparation yielded for '{model}'");
                break;
            }
            match engine.prepare_decode_recipe(&job) {
                Ok(PreparedDecodeRecipe::Cached) => {}
                Ok(PreparedDecodeRecipe::Built) => crate::hostmem::trim_allocator_heap(),
                Ok(PreparedDecodeRecipe::Contended) => contended += 1,
                Err(e) => {
                    crate::hostmem::trim_allocator_heap();
                    eprintln!("[server] eager recipe preparation failed for {job:?} of '{model}': {e}; this recipe remains on demand");
                }
            }
        }
        if contended != 0 {
            eprintln!("[server] eager recipe preparation skipped {contended} busy cache entries for '{model}'");
        }
        if stopping() {
            return Err("server stopped during decode recipe preparation".into());
        }
        Ok(())
    }

    pub(super) fn recipe_card_facts(&self) -> (bool, bool) {
        self.card
            .as_ref()
            .map_or((true, false), |cq| cq.recipe_facts())
    }

    /// A tick gives the usual idle work first use of the card and attempts at most one
    /// recipe. Cached entries can be consumed by consecutive ticks without a timer delay.
    pub(super) fn idle_recipe_tick(&self, stopping: &dyn Fn() -> bool) -> bool {
        let Ok(_op) = self.card_op.try_lock() else {
            return false;
        };
        if stopping() {
            return false;
        }
        // Connection-close work can have lost the lock to the recipe worker. Retry it
        // even with a card-queue waiter, and observe card ownership only for recipes.
        self.idle_work_locked();
        if self
            .slot
            .lock()
            .unwrap()
            .decode_recipes
            .front()
            .is_none_or(|job| job.ready_at > Instant::now())
        {
            return false;
        }
        let (owns, external) = self.recipe_card_facts();
        self.prepare_idle_recipe(owns, external, stopping())
    }

    /// Called with the operation lock held. Admission observes wait tickets and operation
    /// claims under the slot lock. Once started, a recipe finishes before releasing the engine.
    pub(super) fn prepare_idle_recipe(&self, owns: bool, external: bool, stopping: bool) -> bool {
        let (engine, pending) = {
            let mut s = self.slot.lock().unwrap();
            let ready = matches!(s.lifecycle, Lifecycle::Ready(_)) && s.engine.is_some();
            let turn_pending = self
                .turn
                .chats
                .lock()
                .unwrap()
                .iter()
                .any(|c| c.pending && Some(c.idx) == s.resident_idx);
            let elapsed = s
                .last_activity
                .elapsed()
                .as_millis()
                .try_into()
                .unwrap_or(u64::MAX);
            let quiet = crate::verified::recipe_dwell_elapsed(
                elapsed,
                RECIPE_IDLE_DWELL.as_millis() as u64,
            );
            if !crate::verified::recipe_idle_starts(
                ready,
                s.active_requests,
                s.waiting.iter().sum(),
                self.lanes.sessions() + self.embeds.sessions(),
                self.turn.blockers.load(Ordering::SeqCst),
                s.idle_due,
                turn_pending,
                owns,
                external,
                stopping,
                quiet,
            ) {
                return false;
            }
            let Some(front) = s.decode_recipes.front() else {
                return false;
            };
            if front.ready_at > Instant::now() {
                return false;
            }
            (
                s.engine.take().unwrap(),
                s.decode_recipes.pop_front().unwrap(),
            )
        };
        let prepared = engine.prepare_decode_recipe(&pending.job);
        if engine.is_poisoned() {
            let why = match &prepared {
                Err(e) => e.clone(),
                Ok(_) => {
                    "engine stream drain failed during idle recipe preparation; discarded".to_string()
                }
            };
            let full_why = self.dispose_poisoned_engine(engine, why, false);
            eprintln!("[server] engine poisoned during idle recipe preparation: {full_why}");
            self.publish_engine_event();
            return false;
        }
        let mut s = self.slot.lock().unwrap();
        s.engine = Some(engine);
        let queue_empty = s.decode_recipes.is_empty();
        match prepared {
            Ok(PreparedDecodeRecipe::Cached) => {
                drop(s);
                if queue_empty {
                    crate::hostmem::trim_allocator_heap();
                }
                true
            }
            Ok(PreparedDecodeRecipe::Built) => {
                drop(s);
                crate::hostmem::trim_allocator_heap();
                false
            }
            Ok(PreparedDecodeRecipe::Contended) => {
                s.decode_recipes.push_back(PendingDecodeRecipe {
                    ready_at: Instant::now() + RECIPE_RETRY_DELAY,
                    ..pending
                });
                false
            }
            Err(e) => {
                drop(s);
                crate::hostmem::trim_allocator_heap();
                eprintln!("[server] idle recipe preparation failed: {e}");
                false
            }
        }
    }
}

pub(super) fn server_recipe_cache(cfg: &ServerConfig) -> RecipeCache {
    if cfg.no_cache {
        RecipeCache::disabled()
    } else if let Some(dir) = &cfg.cache_dir {
        RecipeCache::at_dir(dir)
    } else {
        RecipeCache::from_env()
    }
}

pub(super) fn reclaim_recipe_staging(cache: &RecipeCache) {
    if let Err(e) = cache.reclaim_abandoned_stages() {
        eprintln!("[server] recipe cache staging cleanup: {e}");
    }
}

pub(super) fn validate_recipe_preparation(
    mode: RecipePreparation,
    mock: bool,
    cache_enabled: bool,
    check_placement: bool,
) -> Result<(), String> {
    if mode == RecipePreparation::OnDemand || mock {
        return Ok(());
    }
    if !cache_enabled {
        return Err("--prepare-recipes eager/idle requires a recipe cache (--cache-dir or GAUDIUM_RECIPE_CACHE)".into());
    }
    if check_placement {
        return Err("--prepare-recipes eager/idle cannot be used with --check-placement".into());
    }
    Ok(())
}

pub(super) fn spawn_idle_recipe_worker(
    state: Arc<AppState>,
    stopping: impl Fn() -> bool + Send + 'static,
) -> Result<thread::JoinHandle<()>, String> {
    thread::Builder::new()
        .name("gaudium-idle-recipes".into())
        .spawn(move || {
            while !stopping() {
                if !state.idle_recipe_tick(&stopping) && !state.idle_fusion_tick(stopping()) {
                    thread::sleep(RECIPE_IDLE_POLL);
                }
            }
        })
        .map_err(|e| format!("start idle recipe preparation: {e}"))
}
