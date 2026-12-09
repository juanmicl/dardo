# Contributing

Thanks for your interest. Dardo is small on purpose: the whole simulator fits in one reading session, and contributions should keep it that way.

## Ways to help

- If you find an invariant that should hold and does not, open an issue with the test that shows it.
- Try controller ideas against the Monte Carlo campaign (`uv run python -m sim.demo mc -n 60`). A change to the controller is only merged if it keeps P(success) at 0.95 or above with the default dispersion.
- If something in the figures or the documentation took you a while to understand, a rewrite will help the next person.

## Before opening a pull request

```bash
uv sync
uv run pytest -q
```

Keep the public surface small: `VehicleParams`, `Gains`, `Controller`, `simulate`.

## Scope

The airframe and gimbal CAD are private while the vehicle is being developed. Questions about the hardware are still welcome, though they may not get a drawing as an answer.
