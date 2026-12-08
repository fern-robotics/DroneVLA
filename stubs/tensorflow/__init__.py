class _Any:
    def __call__(self, *a, **k): return self
    def __getattr__(self, name): return self
    def __getitem__(self, k): return self
    def __iter__(self): return iter(())
def __getattr__(name):
    return object if name == "Tensor" else _Any()
Tensor = object
float32 = "float32"; float16 = "float16"; uint8 = "uint8"; int32 = "int32"; int64 = "int64"; bool = "bool"; string = "string"
