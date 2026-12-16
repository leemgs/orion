# Draft presubmission enquiry — *Nature*

> **Historical — Nature target (before 2026-12-13).** The current target is *Nature Computational Science*; see `presubmission_enquiry_ncs.md`. Kept for reference only.


> Final text for the author to review and send. Check the current enquiry
> procedure and word limit on the Nature website before sending. Nothing here
> has been sent.

**Subject:** Presubmission enquiry — a measurement standard for memory
capacity versus data movement in neural network inference

Dear Editors,

Before submitting the manuscript below, I would like to ask whether it could be
of interest as an Article in *Nature*.

**Title:** Separating memory capacity from data movement in neural network
inference

**Summary.** Running large neural networks is increasingly limited by how
data move between fast and slow memory rather than by arithmetic, and inference
accounts for much of the recurring cost and energy of deployed models. Many
offloading, swapping, caching and compression methods report gains that cannot
be compared, because the operating condition is usually unreported and common
bandwidth-pressure measures reuse the latency they are meant to explain.

The manuscript describes an operating point by two independently measurable
ratios: residency (how much of the active data fits in fast memory) and overlap
(compute time relative to the transfers it must hide). From a conservative
service-time bound it derives two floors that no placement or scheduling policy
can remove, and a minimal reporting contract that lets a reader recompute both
ratios and audit the denominator behind a published speed-up. The same audit
applies to weights, key–value caches, embeddings and retrieval indices.

**The evidence, stated plainly.** Probes on a server processor, on three
accelerators from two vendors (NVIDIA T4 and A100, Google TPU v5e) and on a
355-million-parameter language model decoding from disk show that the protocol
is executable and that latency rises, as predicted, when residency falls.
They do not establish that the overlap ratio predicts the benefit of
overlapping transfers: in the language-model test this prediction failed and was
not reproducible between two sessions, which I report as a negative result. I
make no claim about production serving stacks, models of billions of
parameters, energy, policy rankings or a population of hardware.

**Why I am asking.** I recognise that a *Nature* Article needs broad
consequence, and that the contribution so far is methodological. The decisive
test, whether the operating point identifies the fastest orchestration policy on
production systems, is preregistered in the public repository with its analysis
fixed there (not in an external registry); harnesses for vLLM,
DeepSpeed-Inference and FlexGen are released, but no results from them are
reported. I would value your view on two points:

1. Does a measurement standard of this kind, with the present evidence, fall
   within the scope of *Nature*, or would you prefer to see the preregistered
   production-scale results first?
2. If not, would the work be better suited to a more specialised venue?

**Practical details.** The work is original and not under consideration
elsewhere. AI assistants (Anthropic Claude and OpenAI Codex) wrote and revised
code and text and executed the processor and language-model measurements; the
accelerator measurements were run by me. Provenance is disclosed in the
Methods. Code, data and the preregistration are public at
https://github.com/leemgs/orion. The main text is about 2,400 words with four
display items; I can send the summary paragraph and full text on request.

Thank you for your time.

Sincerely,
Geunsik Lim
College of Information and Communication Engineering, Sungkyunkwan University (SKKU), Suwon, South Korea · leemgs@g.skku.edu · ORCID 0000-0003-1845-7132
