# Draft presubmission enquiry — *Nature Computational Science*

> Optional for this journal (initial submissions are free format and the cover
> letter already states the scope). Final text for the author to review and send
> from the submission portal or editor address; nothing here has been sent.

**Subject:** Presubmission enquiry — a reporting coordinate for memory capacity
versus data movement in neural network inference

Dear Editors,

Before submitting, I would like to ask whether the manuscript below could suit
*Nature Computational Science* as an Article.

**Title:** Separating memory capacity from data movement in neural network
inference

**Summary.** Inference now accounts for much of the cost and energy of deployed
neural networks, and it is limited less by arithmetic than by how data move
between fast and slow memory. Offloading, swapping, caching and compression all
report gains that cannot be compared, because the operating condition is usually
unreported and common bandwidth-pressure ratios reuse the latency they are meant
to explain.

The manuscript describes an operating point with two independently measurable
ratios — residency (how much of the active data fits in fast memory) and overlap
(compute time relative to the transfers it must hide) — and derives, from a
conservative service-time bound, two floors that no placement or scheduling
policy can remove. It states the five assumptions on which that bound rests, and
it proposes a minimal reporting contract that lets a reader recompute both ratios
and audit the denominator behind a published speed-up. The threshold-sensitivity
table shows how far the categorical labels move when the one declared convention
changes, computed from the committed records.

**The evidence, stated plainly.** Probes on a server processor, on three
accelerators from two vendors and on a 355-million-parameter language model
decoding from disk show that the protocol is executable and that latency rises in
the predicted direction as residency falls. They do not establish that the
overlap ratio predicts the benefit of overlapping transfers: in the
language-model test that prediction failed and was not reproducible between two
sessions, which I report as a negative result. I claim nothing about production
serving stacks, models of billions of parameters, energy, policy rankings or a
population of hardware.

**Why I am asking.** The contribution is a computational framework and a
measurement discipline rather than a device result, and its value across
disciplines that compute beyond a memory tier is a hypothesis I have not tested.
The decisive test — whether the operating point identifies the fastest
orchestration policy on production systems — is preregistered in the public
repository with its analysis fixed there. I would value your view on whether a
framework of this kind, with the present evidence, is within scope, or whether
the preregistered production-scale results should come first.

**Practical details.** The work is original, is not under consideration
elsewhere, and has not been discussed with a *Nature Computational Science*
editor. AI assistants (Anthropic Claude and OpenAI Codex) wrote and revised code
and text and executed the processor and language-model measurements; the
accelerator measurements were run by me. Provenance is disclosed in the Methods.
Code, data and the preregistration are public at
https://github.com/leemgs/orion. The main text is about 2,600 words with four
display items and a 150-word abstract; I can send the full manuscript on request.
Publication would be under the traditional subscription route.

Thank you for your time.

Sincerely,
Geunsik Lim
College of Information and Communication Engineering, Sungkyunkwan University (SKKU), Suwon, South Korea · leemgs@g.skku.edu · ORCID 0000-0003-1845-7132
