# Pregame official team X-post discovery
Research only. Implements automatic discovery on verified school domains for the competitive T24 slate. The 38 team-game entries include 37 school sources, of which some were verified school pages rather than matchup-specific preview articles. Little Rock has no verified accessible school source; do not attempt to bypass search robots restrictions. All games with tip at or before actual collection time are excluded.

1. Start from the school's verified source URL and common men's basketball sport/news landing paths; treat guessed landing paths as unverified until successfully read, and honor robots restrictions with a bounded crawler.
2. Extract explicit men's basketball X account links; no generic athletics/women's account conflation, no automatic inference of an account's identity from its handle. Five account mappings independently reviewed from school public pages are included as seeds.
3. Discover recent same-school men's basketball article links in a 14-day window. Extract actual public embeds or exact status links only for explicitly attributable accounts.
4. Try the verified public oEmbed endpoint for discovered exact status URLs. Record URL, account, ID, dates as available, source and actual observation time, HTTP status and hashes. Hold all as unreviewed candidates: do not generate statistical features or numerical probability changes from mere UGC or link existence.
5. Reject new retrieval after scheduled tip even if a post refers to a prior date. Do not treat gaps as negative evidence.

Tests cover wrong-sport accounts, future/old/wrong-domain article rejection, post discovery versus profile links, duplicate embeddings, team-game mapping, and cutoff. Runs on research branch pushes, not scheduled in production. Initial manifest static to today's games; future use requires new game receipts and verified source directory, with larger coverage and held-out grading before deployment.
