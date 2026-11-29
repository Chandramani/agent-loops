---
name: reminders
description: Set a reminder for a specific date and time in /reminders.md. Use when Sam says "remind me" or wants a nudge at a set time.
---

# Reminders

Reminders live in `/reminders.md`, one per line, under the `# Reminders` heading, sorted by time:

```
- 2026-12-04T18:00 Call Mom
- 2026-12-05T09:30 Submit expense report
```

- Time is local, as `YYYY-MM-DDTHH:MM`, 24-hour clock.
- Work out relative days ("Friday", "tomorrow") from `today`. "Friday" means the next Friday after today, or today if today is Friday and the time hasn't passed.
- If Sam gives no time, use 09:00 and say so in your reply.
- Keep the list sorted by time when you add a line.
