# `5_skills` (`skill` Structural Component)

Each reusable procedural skill in Terminus-2 lives in:
  `5_skills/<skill_name>/SKILL.md`

with YAML frontmatter:
```markdown
---
name: example-skill
description: Brief description of when to use this skill
---

# Procedural Instructions
...
```

At rollout startup, Terminus-2 uploads all `SKILL.md` directories into `<workdir>/.skills/` inside the sandbox and injects an `<available_skills>` XML index into the prompt so the agent can `cat` relevant skills on demand.
