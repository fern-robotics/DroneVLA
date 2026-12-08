class _Any:
    def __call__(self, *a, **k): return self
    def __getattr__(self, name): return self
def __getattr__(name): return _Any()
DLataset = object
