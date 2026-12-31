use super::types::{InferenceOutput, InferenceTaskRequest};
use std::error::Error;

pub trait InferenceEngine: Send + Sync {
    fn id(&self) -> &str;

    /// False when a persistent backend exited and must be loaded again.
    fn is_alive(&self) -> bool {
        true
    }

    fn inventory_name(&self) -> Option<&'static str> {
        None
    }

    fn context_limit(&self) -> Option<u32> {
        None
    }

    fn execute(
        &self,
        task: &InferenceTaskRequest,
        on_token: Option<&mut dyn FnMut(&str) -> bool>,
    ) -> Result<InferenceOutput, Box<dyn Error>>;

    fn cancel(&self) {}

    fn supports_cancellation(&self) -> bool {
        false
    }

    fn supports_task_cancellation(&self, _task: &InferenceTaskRequest) -> bool {
        self.supports_cancellation()
    }
}
