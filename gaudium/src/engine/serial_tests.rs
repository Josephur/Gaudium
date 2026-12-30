//! Tests of an engine that serves its lanes one after another.

use std::collections::VecDeque;
use std::sync::{atomic::AtomicBool, Arc, Mutex};

use super::{
    serve_lanes_serially, FeedHead, GenEngine, GenParams, GenReport, LaneFeed, LaneJob, LaneOut,
    LaneView, ModelSpec,
};
use crate::audio::ClipFeatures;
use crate::vision::PreparedImage;

#[test]
fn serve_serial_clears_staged_images_when_audio_setup_fails() {
    struct SerialMediaMock {
        spec: ModelSpec,
        staged_images: usize,
        saw_images_in_text_job: bool,
    }

    impl GenEngine for SerialMediaMock {
        fn spec(&self) -> &ModelSpec {
            &self.spec
        }
        fn max_ctx(&self) -> u64 {
            4096
        }
        fn hbm_bytes(&self) -> [u64; 5] {
            [0; 5]
        }
        fn set_request_images(&mut self, images: Vec<PreparedImage>) -> Result<(), String> {
            self.staged_images = images.len();
            Ok(())
        }
        fn set_request_audio(&mut self, clips: Vec<ClipFeatures>) -> Result<(), String> {
            if clips.is_empty() {
                Ok(())
            } else {
                Err("rejected audio clip".into())
            }
        }
        fn generate_cancellable(
            &mut self,
            prompt_ids: &[i32],
            _params: &GenParams,
            _cancel: Option<&AtomicBool>,
            on_token: &mut dyn FnMut(i32),
        ) -> Result<GenReport, String> {
            if self.staged_images > 0 {
                self.saw_images_in_text_job = true;
            }
            on_token(7);
            Ok(GenReport {
                prompt_tokens: prompt_ids.len(),
                generated_tokens: vec![7],
                ttft_ms: 1.0,
                prefill_tok_s: 1.0,
                decode_ms: 1.0,
                decode_tok_s: 1.0,
                ms_per_step: 1.0,
                stopped_by_eos: false,
                stopped_by_cancel: false,
                forks: Vec::new(),
                teacher_nll_sum: 0.0,
                teacher_nll_count: 0,
                launches: 1,
                tokens_per_launch: 1.0,
                method: "K=0 mock".into(),
                accept_per_pos: Vec::new(),
                drafted: 0,
                draft_accepted: 0,
                sample_check_rows: 0,
                sample_check_mismatches: 0,
                shortlist_rows: 0,
                full_rows: 0,
                ttft_recipe_ms: 0.0,
                reused_tokens: 0,
                prefix_common: 0,
                host_tier: None,
                park: None,
            })
        }
    }

    struct VecFeed(VecDeque<LaneJob>);
    impl LaneFeed for VecFeed {
        fn head(&mut self, _idle: bool) -> FeedHead {
            match self.0.front() {
                Some(j) => FeedHead::Job {
                    exclusive: j.exclusive(true),
                },
                None => FeedHead::End,
            }
        }
        fn take(&mut self) -> Option<LaneJob> {
            self.0.pop_front()
        }
        fn lanes(&mut self, _view: &[LaneView]) {}
    }

    let err_out: Arc<Mutex<Option<Result<(), String>>>> = Arc::new(Mutex::new(None));
    let ok_out: Arc<Mutex<Option<Result<(), String>>>> = Arc::new(Mutex::new(None));
    let e1 = Arc::clone(&err_out);
    let e2 = Arc::clone(&ok_out);

    let mut feed = VecFeed(VecDeque::from([
        LaneJob {
            id: 1,
            prompt: vec![1],
            params: GenParams::default(),
            images: Some(vec![PreparedImage {
                src_width: 1,
                src_height: 1,
                width: 1,
                height: 1,
                grid_h: 1,
                grid_w: 1,
                row_len: 1,
                merge: 1,
                pixels: vec![0],
            }]),
            audio: Some(vec![ClipFeatures {
                frames: 1,
                tokens: 1,
                mel: vec![0.0],
            }]),
            cancel: Default::default(),
            out: Box::new(move |ev| {
                if let LaneOut::Done(d) = ev {
                    *e1.lock().unwrap() = Some(d.report.map(|_| ()));
                }
            }),
        },
        LaneJob {
            id: 2,
            prompt: vec![2],
            params: GenParams::default(),
            images: None,
            audio: None,
            cancel: Default::default(),
            out: Box::new(move |ev| {
                if let LaneOut::Done(d) = ev {
                    *e2.lock().unwrap() = Some(d.report.map(|_| ()));
                }
            }),
        },
    ]));

    let mut mock = SerialMediaMock {
        spec: super::gemma4::tests::e2b(),
        staged_images: 0,
        saw_images_in_text_job: false,
    };
    serve_lanes_serially(&mut mock, &mut feed).unwrap();
    assert_eq!(mock.staged_images, 0);
    assert!(!mock.saw_images_in_text_job);
    assert!(err_out.lock().unwrap().as_ref().unwrap().is_err());
    assert!(ok_out.lock().unwrap().as_ref().unwrap().is_ok());
}
