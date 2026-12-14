"""Transformers adapter. The Hub build includes the same pinned loader as the wheel."""

from transformers import Pipeline, PreTrainedConfig, PreTrainedModel

from .model import Skim


class SkimConfig(PreTrainedConfig):
    model_type = "milk_skim"


class SkimModel(PreTrainedModel):
    config_class = SkimConfig
    main_input_name = "audio"

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *, config, **kwargs):
        obj = cls(config)
        obj.options = {
            "model_id": pretrained_model_name_or_path,
            "cache_dir": kwargs.get("cache_dir"),
            "local_files_only": kwargs.get("local_files_only", False),
            "low_memory": kwargs.get("low_memory", False),
            "format": kwargs.get("format", "safetensors"),
        }
        # Transformers supplies device to the pipeline, after AutoModel construction.
        obj.default_device = kwargs.get("device", "auto")
        return obj

    def load(self, device):
        if not hasattr(self, "runner"):
            self.runner = Skim.from_pretrained(device=device, **self.options)
            self.network = self.runner.model
            self.eval()
        return self

    def forward(self, audio, timestamps=False, mode="verbatim"):
        self.load(self.default_device)
        return self.runner.transcribe(audio, timestamps=timestamps, mode=mode)


class SkimPipeline(Pipeline):
    _load_tokenizer = _load_processor = _load_feature_extractor = False
    _load_image_processor = _load_video_processor = False

    def __init__(self, model, device=None, **kwargs):
        if device is None:
            device = "auto"
        elif isinstance(device, int):
            device = {-1: "cpu", 0: "cuda"}.get(device, str(device))
        device = str(device)
        if device == "cuda:0":
            device = "cuda"
        model.load(device)
        super().__init__(model=model, device=model.runner.device, **kwargs)

    def _sanitize_parameters(self, return_timestamps=None, mode=None, **kwargs):
        if kwargs:
            raise TypeError(f"Unsupported Skim pipeline options: {sorted(kwargs)}")
        options = {}
        if return_timestamps is not None:
            if return_timestamps not in (False, True, "word"):
                raise ValueError("Use return_timestamps='word' for word alignment.")
            options["timestamps"] = bool(return_timestamps)
        if mode is not None:
            options["mode"] = mode
        return {}, options, {}

    def preprocess(self, inputs):
        return {"audio": inputs}

    def _forward(self, model_inputs, **kwargs):
        return self.model(**model_inputs, **kwargs)

    def postprocess(self, model_outputs):
        return model_outputs

    def __call__(self, inputs, **kwargs):
        if isinstance(inputs, list):
            return [self(item, **kwargs) for item in inputs]
        opts = {**self._forward_params, **self._sanitize_parameters(**kwargs)[1]}
        transcript = self._forward(self.preprocess(inputs), **opts)
        result = {"text": transcript.text}
        if opts.get("timestamps"):
            result["chunks"] = transcript.words
        return self.postprocess(result)
