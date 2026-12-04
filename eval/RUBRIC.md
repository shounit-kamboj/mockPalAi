# Relevance rubric (fixed before any judging)

A retrieved question is judged against ONE resume/JD pair. Judge the bank question as written, not a tailored version of it.

## Relevant (1)

A question is **relevant** if answering it would test at least one of:

1. **A JD skill or technology.** A skill, language, framework, tool or technical concept that the job description names or clearly requires. Example: the JD says "REST APIs in Node.js" and the question is about Express middleware or REST design.
2. **A JD responsibility.** Something the JD says the person will do. Example: the JD says "write unit tests" and the question is about mocking or test design.
3. **Resume experience the candidate could be asked about for this role.** A skill, technology or kind of work that appears on the resume AND is plausibly relevant to the role in the JD. Something only on the resume and unrelated to the role doesn't count.

## Behavioural and generic questions

A behavioural or generic question ("Tell me about a conflict on your team") counts as relevant **only if the JD explicitly emphasizes that trait or situation**, such as teamwork, communication, working with stakeholders, leadership, ambiguity or deadlines. A passing word like "team player" in a boilerplate list counts as borderline, not relevant.

## Not relevant (0)

- The technology or topic isn't in the JD and isn't resume experience that fits the role (for example an iOS question for a backend data role).
- The question only matches on a surface keyword. Example: "What is a Java applet?" for a JD that only mentions JavaScript.
- The question is too broken or context-dependent to answer as written.

## Borderline

Flag a judgment as **borderline** (keeping the best-guess label) when:
- the match depends on an adjacent technology the JD doesn't name (for example Vue for a React role), or
- the trait is only mentioned in passing in the JD, or
- the question is very generic CS (for example "What is a hash table?") for a role that doesn't stress fundamentals.

Borderline rows are listed first in `results/review.csv` for hand review. The human label is final.

## Metric

Precision@10 for a pair = (number of relevant questions among the top 10) / 10.
The random baseline is judged with the same rubric, prompt and model, and the judge doesn't know which list a question came from.
