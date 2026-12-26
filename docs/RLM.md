# Differences from the paper

The [paper](https://arxiv.org/abs/2512.24601v2) and this implementation differ
on purpose:

| Paper | Here | Why |
|---|---|---|
| The model sees metadata about the output: a short prefix and the length | It sees the output itself, cut only when long | Simpler to debug and to measure what the model saw. The paper does not define the metadata format. |
| Code sets `state[Final]` and the loop polls it | `SUBMIT(...)` raises | Idiomatic Python, same behaviour. |
| Algorithm 1 lets code start another RLM | Code can only make a plain LM call | The paper contradicts itself: its experiments (sections 3.2 and 4) stop at recursion depth 1. We follow the experiments. |
| No fallback without a final answer | A last LM call answers from the history | Partial answers can be graded. It is a failure mode to measure, not part of the algorithm. |

DSPy's own RLM shows the model a preview of each input value. We leave it out,
because inputs can be large. If answer quality regresses, compare against
bounded previews first.
