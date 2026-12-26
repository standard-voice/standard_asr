<!-- SPDX-FileCopyrightText: The Standard ASR Authors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Writing standard

Write for someone who knows software and has just met Standard ASR. They should be able to predict what a call does and decide what to do next without reading the implementation.

For example, a caller passes a URL and gets a local file error. Explain the rule and show the fix.

> `transcribe()` treats a plain string as a local file path, even if it starts with `https://`. To pass a URL, wrap it in `AudioUrl`.

A style preference can never justify changing a fact, dropping a condition, or changing the spelling of an identifier. [Check the source of the claim](#check-facts-and-changes-in-meaning) first. For questions of style, use this file, then the [pinned Google rules](#appendix-the-pinned-baseline-rule-by-rule), then the surrounding text.

## Scope

Apply this standard to the English a reader encounters in these places.

- In `src/` and `tests/`, cover docstrings, comments, and assertion messages. Review English comments everywhere else too, including scripts, workflows, and configuration files.
- In the library and tools, follow the message to the person who reads it. Errors, logs, warnings, diagnostics, CLI help, schema descriptions, and server messages count. Look inside `raise` statements, `Field(description=...)`, and WebSocket frames.
- In `docs/`, cover English Markdown outside `docs/internal/` and `docs/site/`. The [website](docs/site/README.md) has its own code conventions. Review the English the site renders, including examples on the home page.
- At the root, cover `README.md`, `CONTRIBUTING.md`, `AGENTS.md`, `RELEASING.md`, `TERMINOLOGY.md`, this file, and new `CHANGELOG.md` entries.
- On GitHub, cover issues, comments, pull request descriptions, and commit messages.

Four places introduce the project. They are `README.md`, `docs/content/index.md`, the opening of `AGENTS.md` before the first `##` heading, and the home page in `docs/site/app/(home)/page.tsx`. These front-door surfaces may use longer sentences, contractions, and a familiar figure of speech such as “USB-C for ASR”. Make the claim testable. For instance, show which part of an application stays the same after someone installs a second plugin.

This standard excludes license text, SPDX headers, working notes under `docs/internal/` and `work/`, older changelog entries that predate the standard, and Chinese documents. Keep Chinese documents in Chinese unless a translation has been approved. A translation error can change a rule of the protocol. Apply the [repository writing rules](AGENTS.md#writing) to every line you add.

## Three tiers

Use the first case that fits.

1. **Exact text.** Preserve identifiers, literal values, cross-reference targets such as a `:class:` role, code spans, fenced blocks, and example input and output. That includes `>>>` and `...` lines. An edit to prose leaves these alone. Correct a wrong example deliberately. Run it again and show what it printed. If the output itself needs fixing, fix the code that produced it. Never edit expected output to silence a checker. Comments inside examples follow the next rule.
2. **Comments.** Explain a reason, a constraint, or a consequence that the code alone cannot show. Put the comment beside the relevant code. Preserve directive syntax such as `# noqa` or `# pragma: no cover`. Apply this rule to any explanation after the directive. Run an example again after editing its comments.
3. **Other prose.** Apply the rest of this standard in full. This includes public and private docstrings, strings a person can see, and all Markdown in scope.

## Write for the reader

### Lead with the fact the reader came for

Start with the action or result. Put an exception beside the rule it qualifies. Give prerequisites before the step that needs them.

Name the actor when it helps. The application supplies a parameter, the runtime checks it, and the engine transcribes the audio. Use the passive voice when the actor is unknown, already clear, or irrelevant. Never invent an actor to make a sentence active.

Give each sentence one job. After about 25 words, look for a place to split it. Keep a longer sentence when splitting it would separate a condition from its rule. Use ordinary grammar, including articles. Two kinds of labels can use fragments or omit articles. They are `argparse` help strings and Pydantic field descriptions.

### Use terms the reader can place

Use the names in [TERMINOLOGY.md](TERMINOLOGY.md). Avoid the synonyms it forbids. Some terms have several listed senses. Use only those senses and make the meaning clear in context. An engine can serve several models, for example. Calling the engine a model to vary the prose obscures that relationship.

Use words your reader knows, terms in the glossary, and names from the code. Explain an unfamiliar term at first use or choose a plainer word. Tell readers what a code name does when they first need it. Expand unfamiliar acronyms. Common ones such as API and HTTP need no introduction.

Keep the precise domain term even when a general word list suggests another word. Use the [accepted vocabulary](.vale/styles/config/vocabularies/StandardASR/accept.txt) for the checker. Review the claim even if every word passes. For a controlled vocabulary such as the `DIAG_*` codes, follow the glossary to the source in the code.

Three consecutive nouns are a useful upper limit. If their relationship is unclear, spell it out. Write “the limit on the size of an audio frame”. Keep established terms such as “streaming” and “diarization”. Do not join unfamiliar words with hyphens to make a term.

### Cut filler, not meaning

Delete sentences that announce an explanation, praise the design, or repeat a conclusion. Replace an unsupported benefit with an example a reader can check. Keep limits, uncertainties, and failure conditions. Avoid jokes, idioms, and cultural references in instructions. Describe an error in proportion to its consequences and leave out blame.

Keep related ideas in a paragraph. Use a list for steps or parallel items and a table for a comparison. Let the editor wrap Markdown prose. Docstrings and comments follow the code line length.

## What each surface needs

### Docstrings

A public docstring tells callers what they can rely on. Use the Google structure configured in [pyproject.toml](pyproject.toml). Open with a short summary. Explain the inputs, return value, limits, side effects, and errors. When options interact, say who decides and which rule wins. Repeat a type annotation only if you can add useful detail.

For instance, a signature can tell a caller that `Segment.start` accepts `None`. The docstring explains that the caller must still supply the field and cannot supply an end time without a start.

A private docstring should help the next maintainer. A test docstring describes the behavior the test protects. A test needs no docstring just to fill a template.

### Messages and instructions

Name the operation or input that failed. Offer a remedy the recipient can actually use. If there is none, say what happens next. Give one concrete action per instruction, including a `hint=` field. An imperative verb often works well.

Start a warning with the risk or loss, then explain what to do. Keep the data in a structured diagnostic intact when you edit its message. A change to its code or fields is a separate decision.

Reserve the uppercase RFC 2119 words `MUST`, `MUST NOT`, `SHOULD`, and `MAY` for stating or quoting a specification rule. Name the party responsible. In an error, state the constraint directly. For example, [the language validator](src/standard_asr/contract/language.py) reports `candidate_languages cannot contain 'auto'.`

### GitHub writing

Start an issue or pull request with the problem and the behavior it produces. Give enough detail for someone outside the discussion to reproduce it. Say what you verified and what remains untested. Include the history of a draft only when it explains a decision.

Follow [AGENTS.md](AGENTS.md#writing) for commits. Use a concise imperative subject. Keep one logical change per commit. [Cite the evidence or explain the decision](#check-facts-and-changes-in-meaning).

## Spelling and characters

### Spelling

Use [American spelling](TERMINOLOGY.md#spelling). Keep the original spelling of identifiers and third-party names. For example, “The canceled task raises `CancelledError`.”

### ASCII runtime strings

Use ASCII for the fixed text the library and tools emit. This keeps messages readable on consoles with limited character support. The CLI status markers are `[OK]`, `[FAIL]`, `[WARN]`, and `[INFO]`. Preserve the original characters in transcripts, paths, and other data you quote back to a user. Show such values in code spans in documentation.

Leave emoji and pictographs out of everything we write or ship. Documentation, comments, and docstrings can use typographic and mathematical symbols such as →, ⊆, §, ±, and ×.

[The Vale rule](.vale/styles/StandardASR/Emoji.yml) lists individual characters and excludes three entire ranges, U+2600 to U+27BF, U+2B00 to U+2BFF, and U+1F000 to U+1FAFF. These include dingbat check marks and U+2715. Use the ASCII markers above for status and the multiplication sign U+00D7 for multiplication.

## Check facts and changes in meaning

Find the source that owns each claim.

- [The specifications](docs/content/specification/) define the requirements for the protocol, wire API, CLI, and download policy.
- A Python signature and its docstring define what the API promises.
- The implementation shows what this version does. A test gives evidence for the behavior it exercises.
- [TERMINOLOGY.md](TERMINOLOGY.md) defines the terms and points to the code that owns each controlled vocabulary.

Check every claim about the code against the code. If the sources disagree, determine whether the description is wrong, the implementation has a defect, or the design needs a decision. A design note can explain intent. The published contract still governs. Treat code that violates the protocol as a defect until the protocol changes.

If an authority settles the question, name the defect in the commit message and cite the path and line. Quote the original words when that helps. If no source settles it, state the decision and its reason. Change the source that owns the fact and update its other descriptions. An edit that only changes wording needs no such note.

Resolve ambiguity about behavior before rewriting a claim. If the decision belongs to someone else, record the open question, leave that passage alone, and continue with independent edits. Open an issue if the question outlives the change.

## Deltas from the Google guide

These choices take precedence over the [baseline](#appendix-the-pinned-baseline-rule-by-rule). Keep each exception and its setting in [.vale.ini](.vale.ini) together. Add or remove both in the same change.

### Punctuation and sentence structure

- Leave a space on each side of an em dash, as in `word — word` (`Google.EmDash`).
- Put punctuation outside a closing quote when quoting an exact string, value, or message. Preserve punctuation that belongs to the literal (`Google.Quotes`).
- Use passive voice when naming the actor adds nothing. “The request is rejected with 422” is fine (`Google.Passive`).
- Try a short sentence first. A semicolon may join two closely related clauses. Parentheses may carry a qualification that matters to the contract (`Google.Semicolons` and `Google.Parens`).
- Spell out verbs such as “is not”. Readers need to see a negation in a contract. The four [introductions](#scope) may use contractions (`Google.Contractions`).
- Expand an acronym only if readers may not know it. API, CLI, HTTP, JSON, PCM, URL, and WAV can stand alone (`Google.Acronyms`).
- After a colon within a sentence, start in lowercase. Capitalize the next word after a label such as `**Pre-1.0:**`, a goal ID such as `G.1:`, or a docstring section key such as `Args:` (`Google.Colons`).

### Voice and context

- Address the reader as “you”. A direct quote may use the speaker's first person. The `Google.FirstPerson` rule also matches the loop index `i`.
- Use “we” only when speaking for the project in the files listed for `Google.We`. These are `README.md`, `CONTRIBUTING.md`, `AGENTS.md`, `RELEASING.md`, `TERMINOLOGY.md`, this file, the documentation overview, the mission and goals pages, and `docs/compatibility-advisories.md`. Elsewhere, name the actor.
- A numbered heading in a specification or a step-by-step guide gives readers a stable reference. Preserve existing numbers. Before numbering headings in another English file, check that it belongs on the `Google.HeadingPunctuation` exception list and add it there first.
- In `tests/`, comments on opposite sides of an assertion can form a single sentence. Put any elided code inside a code span. The `Google.Ellipses` exception also covers `plugins/discovery.py` because its doctest continuation lines look like prose to the checker.

## Enforcement

Run both [repository checks](CONTRIBUTING.md#git-hooks-prek) from the root.

```bash
prek run --all-files
uv run pytest
```

The test suite runs on push. The first command alone misses it. For a focused review, use the following checks.

| Check | What it covers |
| --- | --- |
| `uv run ruff check` | Google docstring structure through pydocstyle. Tests and sample code under `docs/` are exempt from the structure checks. |
| `uv run ruff format --check` | Code formatting, including Python examples in Markdown. |
| `scripts/vale.sh --gate` | Google, StandardASR, and Vale rules. Even a suggestion fails the gate. |
| `scripts/vale.sh --selfcheck` | Temporary violations in a copy of the directory layout. Run this when changing a rule, configuration, or target. |
| `uv run pytest --no-cov tests/test_style_baseline.py` | Names and status of every Google rule in the appendix. |

[The Vale wrapper](scripts/vale.sh) owns the target and exemption lists. It checks Markdown in scope and the Python comments and docstrings it can extract from `src/` and `tests/`. When adding a root Markdown file, account for it in the wrapper. When splitting a Chinese specification, list each Chinese page separately so the English specifications still get checked.

Review the parts Vale misses. These include module docstrings after SPDX headers, attribute docstrings, other Python string literals, comments in other file formats, English rendered by the site, and GitHub text. Review new changelog entries by hand. Vale skips the whole file because it cannot separate those entries from the older ones.

A disabled check can reflect a deliberate [style choice](#deltas-from-the-google-guide) or a limitation of the checker. In the second case, keep applying the rule. Use the serial comma even though `Google.OxfordComma` misreads pairs as lists. Keep one space after a sentence even though `Google.Spacing` misreads dotted names in Python `Raises:` sections.

Fix false positives at the narrowest scope possible. Record the reason in `.vale.ini` and update this file and the appendix together. Preserve an accurate sentence when the checker gets it wrong.

## Checklist before you commit

Read the relevant sections before writing. Check the result from the reader's point of view.

- Can the reader find the action or result first and understand each term?
- Could you replace a vague claim or invented expression with a checkable fact?
- Did you check the code, limits, conditions, and exact values? Did you run any example you changed?
- Do comments explain reasons, docstrings describe promises, errors name the failure, and warnings explain the risk?
- Did you check spelling, punctuation, use of “we”, ASCII in emitted text, and line wrapping in Markdown?
- Does each uppercase requirement state a specification rule and name who must follow it?
- Does the commit name the defect and its authority or explain the decision and its reason?
- Did `prek run --all-files` and `uv run pytest` pass? Did you run any other checks the change needs?

## Appendix: the pinned baseline, rule by rule

The repository includes [Google v0.7.1](.vale/styles/Google/). This Vale package implements part of the Google developer documentation style guide. Use the pinned rules below. The online guide provides background. See [the package notes](.vale/styles/README.md) for the upstream tag and update procedure.

“Off” means the checker is disabled everywhere. “Off in Python only” and “minus named files” narrow that exception. Read `.vale.ini` for the reason and [the project rules](.vale/styles/StandardASR/) for additional checks.

The [accepted vocabulary](.vale/styles/config/vocabularies/StandardASR/accept.txt) also affects coverage. It accepts `sees` and `tells`, the only two verbs `Anthropomorphism` checks. It also allows `best`, `guarantee`, and `latest`. Review each use.

Follow the [upgrade instructions](.vale/styles/README.md) in a separate commit. Record the version there and here, then update this table. [The baseline tests](tests/test_style_baseline.py) check rule names and status. Review the summaries against the rule files.

| Rule | What it asks for | Status here |
| --- | --- | --- |
| `AMPM` | Write clock times as `9:00 AM`, with a space before it. | Enforced |
| `Acronyms` | Expand an unfamiliar acronym on first use. | Off |
| `Anthropomorphism` | Do not give software human qualities. This checks only `sees` and `tells`. | Enforced |
| `Colons` | Start lowercase after a colon. | Off |
| `Contractions` | Prefer a contraction to the spelled-out form. | Off |
| `DateFormat` | Write dates as `July 31, 2016`. | Off in Python only |
| `Ellipses` | Avoid an ellipsis in a sentence. | Enforced, minus named files |
| `EmDash` | Set em dashes tight, with no surrounding spaces. | Off |
| `ExcessiveClaims` | Avoid unverifiable claims such as `best`, `simplest`, `fastest`, `guarantee`. | Enforced |
| `Exclamation` | No exclamation points. | Enforced |
| `FirstPerson` | Avoid first-person singular pronouns. | Off |
| `Gender` | Do not use a gendered pronoun as the neutral one. | Enforced |
| `GenderBias` | Use gender-neutral role nouns. | Enforced |
| `HeadingPunctuation` | No period at the end of a heading. | Off in Python only, minus named files |
| `Headings` | Use sentence-style capitalization in headings. | Off in Python only |
| `Jargon` | Avoid jargon the audience may not share. | Enforced |
| `Latin` | Write out `for example` and `that is`. | Enforced |
| `LyHyphens` | No hyphen after an adverb ending in *-ly*. | Enforced |
| `OptionalPlurals` | No parenthesized plurals (`file(s)`). | Enforced |
| `Ordinal` | Spell out ordinals in text. | Enforced |
| `OxfordComma` | Use the serial comma. | Off |
| `Parens` | Use parentheses judiciously. | Off |
| `Passive` | Prefer active voice, naming the actor. | Off |
| `Periods` | No periods inside an acronym. | Enforced |
| `Quotes` | Put commas and periods inside quotation marks. | Off |
| `Ranges` | Omit `from` and `between` before a hyphenated range. | Enforced |
| `Semicolons` | Use semicolons judiciously. | Off |
| `Slang` | No internet slang abbreviations. | Enforced |
| `Spacing` | One space after sentence-ending punctuation. | Off in Python only |
| `Spelling` | Use American spelling. | Enforced |
| `Timeless` | Avoid time-bound words such as `currently`, `latest`, `soon`. | Enforced |
| `Units` | No-break space between a number and its unit. | Enforced |
| `We` | Avoid first-person plural. | Enforced, minus named files |
| `Will` | Prefer the present tense over `will`. | Enforced |
| `WordList` | Use the guide's preferred term. | Enforced |
| `WordListCase` | Use the guide's capitalization for a term. | Enforced |
