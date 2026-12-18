# Public X evidence route — research only

## Real observed example
Six pregame-discovered High Point men's basketball X posts were reproduced in two public publishers: the school's December 16 prior-game recap and the Hellenic Basketball Federation December 17 college roundup. The school separately identifies @HPUMBB as its official account. Direct post page reads were unavailable in chat web search; the official public embed endpoint is independently tested by the workflow. The manual record preserves exact post IDs, publication dates as displayed (not fabricated exact posting timestamps), URLs, observation time, attribution and paraphrases. The publisher posts establish coverage, **not** direct X retrieval or a prediction signal. Five are previous-game highlights, one general gratitude. None provides independently confirmed current team readiness, availability, or role change; all six carry empty facts.

The same prior-game recap provides a genuinely contextual signal: coach Flynn Clayman expressed dissatisfaction with the team's sluggish early effort and described the bench improving the team's performance, despite a 28-point victory. This is a documented coach-identified issue, not inferred feelings or an automatic penalty. The supplemental snapshot adds that single observation to the existing first-ranked-opponent observation. The earlier 19-game snapshot remains immutable. No probability change.

## Retrieval ladder
1. Public, searchable exact post URL; public publisher embedding or quoting with original ID and known account attribution.
2. X public oEmbed interface for known exact post IDs (registered endpoint https://publish.x.com/oembed; see https://oembed.org/providers/x). Require exact author, exact ID, and nonempty actual post text in response; exclude profile links, sign-in shells, and generic HTML. No private APIs, authentication bypasses, paid API, or full timeline collection.
3. Publisher embed extraction from actual public HTML; enforce expected account. Unreviewed extracted candidates cannot become model inputs. Review context and chronology, deduplicate, and retain source.
4. If access remains unavailable, news, official interviews and publicly accessible transcripts continue as independent sources. Missing social coverage cannot be interpreted as a negative team signal.

A later probe is deliberately labeled only an accessibility test. The frozen manually reviewed publisher evidence is not promoted to factual social-model features without independently verified precision and material content. The public artifacts intentionally retain only post IDs, hashes, and paraphrases, not full retrieved text. No user credentials or paid API billing have been configured. API-based timeline discovery would require separate authorized access; official X developer documentation indicates usage-based billing (https://docs.x.com/x-api/getting-started/pricing).

## Validation
Run `python -m unittest -v test_cbb_human_intelligence test_cbb_human_x_research` with requests, lxml, numpy and scipy. Research workflow attempts real retrieval, stores diagnostic JSON, and validates the addendum. No regular schedule or production changes. No new accuracy evidence; use same-time later baseline and independent walk-forward before promotion.
