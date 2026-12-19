# Design rules for the Stock Signals page

Rules for `tracker/template.html` (the live page and the practice page). Follow these when changing the layout or styles.

## Never use

- **No colored stripe or highlight bar across the top of a card.** That includes the red (or green) border along the top of the "Strongest calls today" cards. Show a card's direction with the "Likely up / Likely down" pill, the meter and the badges instead, and keep card borders a plain thin neutral line.

## Company logos

- Each stock shows its company logo on a small rounded tile next to the ticker (biggest on the pick of the day). The tile is always white so logos look the same in light and dark mode; a mostly-white logo gets a dark tile.
- Logos are saved in `docs/logos/` by the daily run (`tracker/logos.py`), so the page never loads images from another site. When no logo is found, the tile shows the company's first letter instead.

## Fonts

- Text uses **IBM Plex Sans**; prices, percents, tickers and other numbers use **IBM Plex Mono**, so figures line up like a trading screen. Both load from Google Fonts, with system fonts as the fallback.
- When adding a new number style, add its selector to the Plex Mono rule at the end of the `<style>` block.
