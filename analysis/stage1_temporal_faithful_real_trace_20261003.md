# Real Temporal Frame Diagnostic

Protocol: `faithful-upstream`.

Instrumented single-seed diagnostic, not production latency or independent quality evidence. Cache epoch means the prior query producing returned cache, not an assertion that every reused KV slot was freshly computed then.

## Official

Subset successes: 4/4.

- queries: 52
- cached_queries: 48
- cached_camera_samples: 96
- current_as_previous_samples: 96
- previous_differs_from_cache_epoch_samples: 96
- static_same_image_samples: 96
- model_tensor_changed_from_previous_query: 48

Batch complete: False; exit code: 3.
Deferred conditions: [{'label': 'georeuse', 'reason': 'No complete case artifact set'}].
