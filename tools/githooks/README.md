# Git hooks (optional)

Two hooks that check what a commit publishes, before it is made:

| Hook | Refuses |
|---|---|
| `pre-commit` | an identity git made up from the login and the machine (an address in a private DNS zone such as `.local`, or one with no dot in its domain), and staged files that fail `tools/hygiene.sh --staged`: secrets, private addresses and host names, local paths, the site's own names, e-mail addresses, large files, build output and weights (AGENTS.md section 9) |
| `commit-msg` | a commit message with a secret, a site value or an e-mail address (`noreply` addresses pass) |

Install them in a checkout (each worktree reads them from its own `tools/githooks/`):

```bash
git config core.hooksPath tools/githooks
```

With `core.hooksPath` set, git no longer runs the hooks of the repository's own hooks directory
(`.git/hooks`). Each hook here therefore runs the hook of the same name in that directory after its own
checks pass, so a local hook installed there keeps working. Remove the setting with
`git config --unset core.hooksPath`.

The site's own names (host names, domains, user names, mount points) are an extended regular
expression in `GAUDIUM_HYGIENE_SITE_RE`, read from the environment or from the gitignored
`config.env` at the top of the checkout or of the repository's main checkout:

```bash
# config.env (never committed)
GAUDIUM_HYGIENE_SITE_RE='myhost|mydomain\.example|/srv/mydisk'
```

Without it the generic checks still run. The hosted CI runs `tools/hygiene.sh` on every pull
request and push, without site names. Exceptions go in `tools/hygiene.allow`, each with its
reason.
