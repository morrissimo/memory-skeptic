# Security

Please report vulnerabilities privately through GitHub: **Security → Report a vulnerability** on this repository. Don't open a public issue for them.

Things worth knowing when judging impact:

- The hook runs locally as you, on every Claude Code turn that writes a memory file.
- It sends the memory file, its sibling memory files and an excerpt of the recent conversation to Haiku through your own `claude` CLI login. Nothing goes anywhere else.
- The Haiku child session runs with no tools, no MCP servers, no slash commands, hooks disabled and session persistence off.
