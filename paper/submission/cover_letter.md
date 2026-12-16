# Cover letter — *Nature Computational Science*

Dear Editors,

Please consider the manuscript "Separating memory capacity from data movement
in neural network inference" for publication as an Article in *Nature
Computational Science*.

**The problem.** Running large neural networks is now limited less by
arithmetic than by how data move between fast and slow memory, and inference
accounts for much of the recurring cost and energy of deployed models. A large
literature on offloading, swapping, caching and compression reports gains that
are hard to compare: the operating condition of each measurement is usually
unreported, and popular bandwidth-pressure ratios are circular, placing total
step time in both the metric and the outcome it is meant to explain.

**What the manuscript contributes.** It proposes a modelling and measurement
standard rather than a benchmark result. An operating point is described by two
independently measurable, scale-invariant ratios: fast-memory residency and
compute–transfer overlap. The overlap ratio is non-circular by construction,
because compute and transfer are timed separately. A conservative service-time
bound yields two floors that no placement or scheduling policy can remove, and a
minimal set of reported fields lets any reader recompute both ratios and audit
the denominator choices behind a published speed-up. The derivation rests on
five assumptions that the Methods state explicitly, and the manuscript shows how
far its one declared convention moves the categorical labels of a measured grid.
The same audit applies without change to weights, key–value caches, embeddings
and retrieval indices.

**Why *Nature Computational Science*.** The contribution is a computational
framework and a measurement discipline, not a device result. The journal's
readership develops and uses computational techniques across disciplines, where
working sets routinely exceed a memory tier and where reported speed-ups of
staging, out-of-core execution and compression are compared in exactly the
incompatible way described above. A common reporting layer is most useful where
those communities meet, and the coordinate needs only declared capacities,
byte counts and separately timed compute and transfer, so it is not tied to
machine learning. That transfer of the framework is a hypothesis, not a result.

**What the evidence does and does not show.** Proof-of-concept probes on a
server processor, on three accelerators from two vendors (NVIDIA T4 and A100,
Google TPU v5e) and on a 355-million-parameter language model decoding from disk
show that the protocol is executable and that latency rises in the predicted
direction as residency falls; one accelerator sweep reaches both sides of the
derived overlap boundary. They do not establish that the overlap ratio predicts
the benefit of overlapping transfers: in the language-model test (one machine,
protocol fixed before measurement, two sessions) this prediction failed and was
not reproducible between sessions, and we report it as a negative result. We
state plainly that this is not independent validation of the boundaries, and we
make no claim about production serving stacks, models of billions of parameters,
energy, policy rankings, per-device boundaries or a population of hardware.
95% bootstrap intervals for each processor point's mean accompany the processor
table, and the public repository keeps measured output separate from a clearly
labelled simulated backend.

The framework's predictive value — whether the operating point identifies the
fastest orchestration policy on production systems — remains to be tested. That
test is preregistered in the repository (not in an external registry), with its
analysis locked there, and measurement harnesses for three production serving
stacks (vLLM, DeepSpeed-Inference and FlexGen) are released; no results from
them are reported in this manuscript.

AI assistants (Anthropic Claude and OpenAI Codex) wrote and revised code and
text and executed the processor and language-model measurements; the
accelerator measurements were run by the author. This use and the provenance of
the measurements are disclosed in the Methods.

**Prior discussions and related work.** We have had no prior discussion of this
work with a *Nature Computational Science* editor, and no related manuscript is
under consideration or in press elsewhere. All reported data and analysis code
are available during review at https://github.com/leemgs/orion. The work is
original and the author has approved the submission.

**Publishing route.** We intend to publish under the traditional subscription
route, which carries no article processing charge.

Sincerely,

Geunsik Lim
College of Information and Communication Engineering, Sungkyunkwan University (SKKU), Suwon, South Korea · leemgs@g.skku.edu · ORCID 0000-0003-1845-7132
