# Writing Style Guide

---

## 1. One sentence, one point; one paragraph, one idea

Long sentences hide reasoning. When a sentence carries more than one main point, the reader must hold the first idea in mind while parsing the second, and often loses both. Keep sentences short. When a sentence starts to feel heavy, look for a subordinate clause that could stand alone.

The same principle applies at the paragraph level. Each paragraph should develop a single idea from its opening statement through to its consequence. If a paragraph is doing two jobs, split it.

**Avoid:**
> The estimation of sea level change using a combination of data sources which provide complementary constraints on the model space parameters can be improved through the use of a joint inversion.

**Prefer:**
> A joint inversion combines data sources with complementary constraints. This improves estimates of sea level change.

---

## 2. Voice and person

Use active constructions with "we" throughout. This is the standard in geophysical writing and produces clearer, more direct prose. Passive voice is used sparingly, and only when the subject is genuinely a result or process rather than the authors.

**Prefer active:**
> We combine GPS displacement data, gravity data, and tide gauge records in a joint inversion.

**Passive is acceptable when the subject is a result:**
> It can be shown that the data provides no information without a prior constraint.
> It follows that the constraint set is bounded.

---

## 3. Keep the action in the verb; avoid stringing nouns together

These two problems share the same cause: both bury meaning inside noun phrases. When verbs are turned into nouns, the reader has to extract the action from a package it was not meant to travel in. When nouns are chained, each one modifies the next but none of them does any work. The fix in both cases is the same: put the action back in a verb, and break noun chains with a preposition or relative clause.

**Verbs disguised as nouns — avoid:**

| Avoid | Prefer |
|---|---|
| we perform an estimation of the coefficients | we estimate the coefficients |
| the data provides a constraint on the property vector | the data constrains the property vector |
| we make use of a combination of | we combine |
| this leads to a simplification of | this simplifies |
| we carry out a comparison of | we compare |

**Noun chains — no more than two or three nouns in sequence:**

| Avoid | Prefer |
|---|---|
| the sensitivity kernel gradient calculation | the calculation of the sensitivity kernel gradient |
| the data space direct sum construction | the construction of the data space as a direct sum |
| the truncation degree convergence behaviour | convergence with respect to the truncation degree |

---

## 4. Use logical connectives precisely

Short connectives carry significant logical weight. A reader unfamiliar with the conventions of scientific prose may treat them as decoration, but a reader who knows the field will notice immediately if one is used wrongly. Each connective below has a specific job; do not use them interchangeably, and do not use them as generic paragraph transitions.

| Connective | Use |
|---|---|
| **Indeed,** | Elaborates or strengthens the preceding claim |
| **Moreover,** | Adds a related point of equal or greater weight |
| **In particular,** | Narrows to a specific case of what was just said |
| **It follows that** | Signals a logical consequence |
| **We note that** / **Note that** | Draws attention without claiming a major result |
| **However,** | Introduces a contrast or qualification |
| **Conversely,** | Introduces the logical opposite or reverse case |

---

## 5. Distinguish assumption from result

Readers who are not specialists in your subfield cannot always tell what is established, what is being assumed, and what is being claimed for the first time. Make this explicit through consistent use of the following forms.

| Situation | Preferred phrasing |
|---|---|
| Introducing an assumption | "We assume that...", "Suppose that...", "Let..." |
| Stating a known result from the literature | "It is known that...", "It has been shown that... (Author, year)" |
| Claiming a logical consequence | "It follows that...", "We therefore obtain..." |
| Claiming a new result | "We show that...", "We find that..." |
| Drawing attention without claiming a result | "We note that...", "Note that..." |

Avoid "it is clear that" and "obviously". What is clear to the writer is not always clear to the reader, and claiming clarity does not create it.

---

## 6. Signpost at every scale

A reader should always know where they are, what the current paragraph is doing, and where it is heading. This applies at the level of the sentence, the paragraph, and the section.

Open each paragraph with a sentence that states its aim or subject. Open each section with a sentence that says what the section accomplishes, not just what it covers.

**Avoid:**
> Having established the basic framework in the previous section, and noting that the data space is finite-dimensional, we now turn to...

**Prefer:**
> We now consider the case of data errors.
> To apply this result practically, we must determine which values of $w$ are compatible with the data.
> We proceed by introducing the joint data-property mapping.

Close each paragraph not by restating what was just shown, but with a consequence of the result, a limitation, or a pointer to what follows.

**Avoid:**
> Thus we have shown that the data provides no information in the absence of a prior constraint.

**Prefer:**
> It is now clear that to learn anything about the model from the data, a suitable prior constraint must be provided.

---

## 7. Earn a term before defining it

Do not introduce a technical term or symbol by definition alone. Before defining something, give the reader a reason to want the definition. One sentence of motivation — why this quantity matters, what problem it solves — makes the definition land.

This applies equally to notation and to named concepts.

**Avoid:**
> We define the propagator matrix $P(r, r', \omega)$ as the continuous matrix function satisfying...

**Prefer:**
> To relate the solution at one depth to its value at another, we introduce the propagator matrix $P(r, r', \omega)$, defined as the continuous matrix function satisfying...

Similarly, introduce symbols before expressions, not after.

**Avoid:**
> $\|u\|_{H^s} \leq r$, where $r > 0$ is the radius of the constraint set.

**Prefer:**
> Let $r > 0$ be the radius of the constraint set. The prior constraint then takes the form $\|u\|_{H^s} \leq r$.

Acronyms should be defined on first use and used sparingly. Do not introduce more acronyms than readability requires.

---

## 8. Use short words

Do not use a long word when a short one will do. This is not about simplifying the ideas; it is about not adding friction between the reader and the argument.

| Avoid | Prefer |
|---|---|
| utilise | use |
| demonstrate | show |
| formulate | set up / state |
| necessitate | require |
| commence | begin |
| in order to | to |
| due to the fact that | because |
| it is worth emphasising that | note that |
| it is important to note that | note that |

---

## 9. Use "this" confidently but unambiguously

"This" at the start of a sentence refers back cleanly to the preceding result, equation, or construction. It works well when the referent is clear. When two candidates exist, name the referent explicitly.

**Clear:**
> This is a new result, extending the reciprocity theorem of Tromp & Mitrovica (1999) to incorporate rotational feedbacks.

**Ambiguous — name the referent:**
> This shows that the constraint is compatible with the data. *(Which result? Name it.)*

---

## 10.

In line maths equations should be reserved for simple expressions, such as stating values or simple relationships. When an equation contains more than one operation, or when it is a key step in the argument, it should be displayed and numbered. This allows the reader to parse it more easily, and to refer back to it later. It also gives the equation the prominence it deserves.


---

## Quick reference: common corrections

| Original phrasing | Revised phrasing |
|---|---|
| it can be noted that | we note that |
| it is worth mentioning that | note that |
| it is clear that | [state the reason it follows, or omit] |
| obviously | [omit, or show why] |
| in order to invert for | to invert for |
| we are able to show | we show |
| there is a need for | we require |
| the data space would be a direct sum | we take the data space to be the direct sum |
| each of these data sources provides different constraints | each source provides different constraints |
| by combining them in a joint inversion, their complementary information can be leveraged | a joint inversion leverages their complementary information |
| we perform an analysis of | we analyse |
| this leads to an improvement in | this improves |
