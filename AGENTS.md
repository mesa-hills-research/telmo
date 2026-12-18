# Notes for coding agents

See `README.md` for usage and `docs/` for implementation details.

- Keep the core library free of dependencies. An optional feature can use a crate behind a small interface of our own. The HTTP client for downloads is one example.
- Include a test with each change in behaviour. Back up claims about accuracy or speed with numbers from the goldens in `tests/` or the benchmarks in `benches/`. Include the command that produced them.
- Use made-up paths and names (`/home/ada`, `C:\Users\Ada`) in tests, fixtures, examples, and docs. Don't use the names of real people or machines.
- Describe the behaviour in a plain sentence in the commit subject. For a release or merge, use `telmo: <sentence>`. See `git log` for examples. Commit messages are public, so explain what changed and why it matters to users.
- Write command output, docs, and comments as you'd explain things to a colleague. Use the fewest plain words that keep the meaning. Separate clauses with a period or a comma rather than a colon or a semicolon.
