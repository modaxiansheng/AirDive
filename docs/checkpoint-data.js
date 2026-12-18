window.AIRDIVE_CHECKPOINT = {
  "as_of": "2026-12-19",
  "rows": [
    {
      "id": "base",
      "name": "LIBERO Base",
      "label": "40 tasks × 50 episodes",
      "version": "Joint",
      "wins": 1905,
      "scored": 2000,
      "planned": 2000,
      "p95_ms": 101.83,
      "target": 92,
      "status": "latency",
      "note": "Success passed 92%. P95 exceeded 100 ms by 1.83 ms. Joint recovered 65 original failures and lost 3 successes. All 2,000 trials moved. The earlier Pose version scored 1,844 with P95 of 73.36 ms."
    },
    {
      "id": "pro",
      "name": "LIBERO-PRO",
      "label": "Four changes × 40 tasks × 50 states",
      "version": "Joint",
      "wins": 6483,
      "scored": 8000,
      "planned": 8000,
      "p95_ms": 422.46,
      "target": 80,
      "status": "met",
      "note": "Matched against 6,082 original successes. Joint recovered 404 and lost 3. Object changes remain hardest at 70.05%. In 413 trials, the arm made no measured progress toward a task waypoint."
    },
    {
      "id": "plus",
      "name": "LIBERO-Plus",
      "label": "40 tasks × 7 changes",
      "version": "Q4 · second panel",
      "wins": 223,
      "scored": 280,
      "planned": 280,
      "p95_ms": 864.3,
      "target": 75,
      "status": "met",
      "note": "The first panel scored 227/280. The two panels share 240 source states. Joint scored 164/280 on the first panel, gaining two successes and losing 65."
    },
    {
      "id": "libero90",
      "name": "LIBERO-90",
      "label": "90 tasks × 50 episodes",
      "version": "Full roster",
      "wins": 1341,
      "scored": 4500,
      "planned": 4500,
      "p95_ms": 480.06,
      "target": null,
      "status": "below",
      "note": "2,517 episodes had no measured first motion. P95 covers the moving subset only."
    },
    {
      "id": "robotwin",
      "name": "RoboTwin 2.0",
      "label": "Randomized · 50 tasks",
      "version": "Stopped",
      "wins": 39,
      "scored": 225,
      "planned": 250,
      "p95_ms": null,
      "target": null,
      "status": "below",
      "note": "329 candidates screened. 50 expert rejections and 54 technical exceptions excluded. 25 valid outcomes still missing."
    },
    {
      "id": "casa",
      "name": "RoboCasa365",
      "label": "Target50 · 5 seeds",
      "version": "Target kitchens",
      "wins": 0,
      "scored": 250,
      "planned": 250,
      "p95_ms": null,
      "target": null,
      "status": "below",
      "note": "Internal Target50 protocol. All 250 attempts failed. Results from later drawer development runs are excluded."
    },
    {
      "id": "dojo",
      "name": "RoboDojo",
      "label": "54 configurations · partial",
      "version": "Four rounds",
      "wins": 214,
      "scored": 3940,
      "planned": 6300,
      "p95_ms": null,
      "target": null,
      "status": "below",
      "note": "Seven configurations complete. Excludes 31 technical exceptions and 2,329 pending trials. Block stacking scored 57/75 on standard layouts and 4/75 on random layouts. Both number arrangement variants scored 0/75."
    }
  ]
};
