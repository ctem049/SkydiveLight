"""V1 CUDA worker for incremental input staging on continuous requests."""

from vllm.v1.worker.gpu_worker import Worker

from .positions import install


class ContinuousWorker(Worker):
    required = False

    def load_model(self, *, load_dummy_weights=False):
        super().load_model(load_dummy_weights=load_dummy_weights)
        install(self.model_runner, required=self.required)


class RequiredContinuousWorker(ContinuousWorker):
    """Explicitly requested staging must be available on every rank."""

    required = True
