# Product idea

The project has two modules, built on the same player tracking: **per-player clips** and **tactical analysis**. What goes into version 1 is fixed in [00-version-1.md](00-version-1.md).

## Module A: per-player clips

From the video of a match, automatically produce, for **each player**, a montage of **all of his ball actions**:

- start of the clip: 2 to 3 seconds before the player receives the ball, to see the reception;
- end of the clip: the end of the action (pass, shot, dribble, loss of the ball), plus 2 to 3 seconds;
- one final video per player.

## Module B: tactical analysis

From the same video, show **how each team plays**:

- top-down view of the match (minimap);
- actual formation, with and without the ball;
- block: height, width, compactness, distance between lines;
- pressing and reaction to the loss of the ball;
- physical data per player: distance, sprints, heatmap;
- a one-page match report.

Professional tools (Hudl, Wyscout, StatsBomb, Second Spectrum) are expensive and target professional clubs. Consumer cameras (Veo, Pixellot) film well but analyze tactics very little. Amateur clubs, academies and African or Arab leagues have almost nothing affordable.

## The service

- Self-service SaaS: the user uploads a video and receives the clips.
- Accepted inputs: tactical camera (fixed wide-angle view of the pitch) and, later, TV video.
- The platform is a **processing tool**: it publishes nothing, keeps nothing, and gives the clips only to the user.

## Targets

- amateur football clubs and academies;
- player agents;
- players who want a recruitment video;
- parents of young players.

## Competition

Indicative prices from Claude's knowledge in mid-2026, **not verified**: check on the websites before any decision.

| Service | Accepted video | Per-player clips | Indicative price |
|---|---|---|---|
| Veo (Player Spotlight feature) | Their camera only, or the Veo Go app | Yes, partly automatic | Camera around €1,000 + annual subscription of about €1,000 or more |
| Trace (PlayerFocus) | Their camera only | Yes, automatic, youth football | Subscription per team and per season |
| Pixellot, Spiideo | Their cameras | Mostly highlights | Hardware + subscription, on quote |
| Hudl (with Hudl Assist) | Uploaded videos | Yes, annotated by humans | From a few hundred to several thousand € per year |
| Wyscout, Hudl Instat | Pro matches of their catalog | Yes, annotated by humans | Licenses of several hundred to a few thousand € per year |
| SkillCorner, ReSpo.Vision, Track160 | TV or tactical | Tracking data, no consumer clips | B2B on quote, often tens of thousands of € per year |
| Nacsport, Metrica Sports | Any video | Cutting done by the club with the tool | Licenses from about €100 to more than €1,000 |
| Kinovea, LongoMatch | Any video | Manual tagging | Free and open source |

**The open niche:** any video as input, no imposed camera, no human, self-service and low price. No known player covers all four at once.

## Envisaged pricing model

Our cost is estimated between €2 and €4 per match (see [later/costs.md](later/costs.md)).

| Offer | Envisaged price |
|---|---|
| Pay per match | €5 to €15 |
| Club subscription (limited number of matches) | €30 to €100 per month |
| Recruitment video of one player | €10 to €30 |
