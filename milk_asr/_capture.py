class Capture:
    """Request-local view. Never patch a shared model or retain other requests."""

    def __init__(self, model):
        self.model = model
        self.inputs = None

    def __getattr__(self, key):
        return getattr(self.model, key)

    def get_encoder(self):
        return self.encode

    def encode(self, input_features, attention_mask):
        cfg = self.model.config.alignment_head_config
        enc = self.model.get_encoder()(
            input_features=input_features,
            attention_mask=attention_mask,
            output_hidden_states=[
                cfg.word_timestamp_layer + 1,
                cfg.word_boundary_layer + 1,
            ],
        )
        self.inputs = enc, input_features, attention_mask
        return enc
