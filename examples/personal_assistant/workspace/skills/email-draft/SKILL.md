---
name: email-draft
description: Draft an email for Sam as a file in /drafts/, and send it only when Sam asks. Use for any email Sam wants written.
---

# Email drafts

Each draft is its own file, `/drafts/<short-slug>.md`, for example `/drafts/priya-pilot-kickoff.md`:

```
To: Priya Shah <priya.shah@acme.example>
Subject: Pilot kickoff on 12 March

Hi Priya,

...

Best,
Sam
```

- Look up the recipient's full name and address in `/contacts.md`. If they aren't there, write the draft with `To:` left as their name only, and tell Sam the address is missing.
- Plain text only: no Markdown in the body.
- Keep it under 120 words, with the facts Sam gave and nothing invented.
- Only call `send_email` if Sam asked you to send it. Sending needs Sam's approval and moves the draft to `/outbox/`.
