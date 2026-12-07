# Football data source registry

Reviewed December 7, 2026. Current and historical coverage depend on the source
snapshot actually fetched. Licensed/provider data stays out of source control.

| Source | Access and permitted use | Availability and restrictions |
| --- | --- | --- |
| OpenFootball JSON and TXT | CC0 public domain, ordinary HTTPS raw asset requests without credentials | Community match dates, teams, fixtures and results. JSON is generated daily from unevenly maintained upstream TXT data. Scope the downloads to reviewed season files. Preserve provenance even where attribution is voluntary. |
| Football-Data.org v4 | Registration and `X-Auth-Token`. Its published free plan offers basic fixtures, delayed results and standings across 12 competitions, with 10 requests per minute. | Free coverage is competition and endpoint dependent. Its attribution is required. No assumption of permission to republish the provider dataset or logos. The project does not have a verified free football account key. |
| API-Football v3 | Protected `x-apisports-key`. Advertised Free tier is 100 requests/day and 10/minute. Local approval and a Free subscription response are required before fixture requests. | Free seasons are limited. Terms and sports rights govern use and redistribution. No verified football key is configured. The client does not request odds, promotions, predictions or paid routes. |
| Football-Data.co.uk | Publisher describes private and academic research limits and at most twice-weekly light automation. | Its policy excludes commercial or AI data training use. This project does not download or schedule this source. |
| StatsBomb Open Data | Selected match and event data under its separate public user agreement, with attribution and logo requirements for publication as specified by the publisher. | Event, lineup and 360 coverage is selective. Owning access to a public repository does not independently establish reuse rights for all downstream experiments. No dataset downloaded. |
| Official league and club websites / RSS | Terms and automated access must be reviewed for each exact feed. | No approved machine-readable news feed for active competitions has been configured. News execution returns the source blocker. No article bodies are retrieved or redistributed. |

Evidence: [OpenFootball JSON and update policy](https://github.com/openfootball/football.json),
[OpenFootball UEFA sources](https://github.com/openfootball/champions-league),
[Football-Data.org terms and attribution](https://www.football-data.org/client/register),
[Football-Data.org free coverage](https://www.football-data.org/coverage),
[API-Football pricing](https://www.api-football.com/pricing),
[API-Football terms](https://www.api-football.com/terms),
[Football-Data.co.uk fair use](https://football-data.co.uk/contact.php),
[StatsBomb source and license](https://github.com/hudl/open-data),
[Premier League site terms](https://www.premierleague.com/en/terms-and-conditions).
