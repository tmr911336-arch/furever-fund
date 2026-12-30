# Demo video script (≤3 minutes, final)

Record the live demo at desktop width (1440×900) or phone width; zoom
~110%, move the cursor slowly, reload the page first so the pool is in
its initial state. Narration ≈ 400 words ≈ 2:50 at a calm pace. All
numbers below are the live gradient-boosting values (Omar 60%, Milo 46%,
Shadow 41%, AUC 0.799).

**[0:00–0:18] Hook — hero**
*On screen: hero, headline, “Need decides. Not cuteness.” chip, stat cards.*
“Donors fund the cutest shelter pets first. The senior, the large, the
black-coated and the special-needs pets wait — and waiting is what costs
shelters most. Furever Fund routes every micro-donation to the pets most
likely to be overlooked.”

**[0:18–0:50] The model — pet grid**
*On screen: scroll to pet cards; pause on Omar, Milo, Shadow badges.*
“Each pet gets a long-stay risk score: the probability it's still waiting
after 90 days. Omar, ten years old, dark coat, one photo, waiting 305
days — 60% risk. Milo 46, Shadow 41. The model is gradient boosting
trained on 14,993 real PetFinder.my starter profiles, cross-validated AUC
0.799, exported to run entirely in your browser — inference costs
nothing, and it matches the original model to twelve decimal places.”

**[0:50–1:30] Allocation — donation slider, match, recurring**
*On screen: slider at $50, sponsor match on; point at match-unlock bar;
toggle “Make it monthly”; watch allocation bars.*
“Give fifty dollars and the sponsor match doubles it — the bar shows how
much of this week's match I've unlocked. The engine splits a hundred
dollars by risk, urgency and unfunded need: Omar and Shadow get most of
it, with fairness caps so no pet takes more than 35% and no shelter more
than 55%. Make it monthly — simulated here, clearly labeled — and that's
twelve hundred a year to the pets who wait longest. I see exactly who my
money helps before I pay.”
*Click Simulated checkout; impact card appears; tap the “Data” variant.*
“Checkout is simulated in the prototype; in production it settles to the
verified shelter's account, earmarked per pet. And I get a shareable
impact card — heartfelt, data, or short.”

**[1:30–1:55] Fresh input — add-a-pet form**
*On screen: photo checklist with guidance estimate + qualitative retake
tips; submit the pre-filled form; show instant score; allocation updates.*
“Judges can test fresh inputs. A shelter adds a pet — the photo checklist
gives qualitative retake tips; we tested it on the Pawpularity data and
the flags barely predict popularity, so we label it a weak prior, not a
score…” *(submit)* “…risk-scored instantly, in the pool, allocation
updated. No retraining, no server call.”

**[1:55–2:30] Shelter dashboard — recommendations by effort**
*On screen: dashboard table, then Omar's ranked recommendations with
effort tags and before/after bars.*
“For shelters, the model also coaches — ranked by risk reduction per
minute of effort. Three bright photos: two minutes of work, Omar's
predicted risk drops 60 to 53%. A longer story buys three more points.
Each suggestion names the A/B test that would prove it. Sometimes the
cheapest donation is a better profile.”

**[2:30–2:50] Trust + cost — model card, cost calculator**
*On screen: scroll through Trust & model card (pause on calibration and
limitations), then cost sliders at defaults.*
“We show our work: plain-language allocation rules, simulated payments
disclosed, and a model card — calibration, and honest limitations,
including signals the starter data couldn't teach the model. And because
the site is static with client-side inference, infrastructure costs about
five cents per thousand active users, against roughly five hundred forty
dollars raised per thousand.”

**[2:50–3:00] Close — back to hero / spotlight**
*On screen: weekly spotlight card or hero chip.*
“Furever Fund: need decides, not cuteness. Fund the overlooked first.
Thank you.”

## Recording checklist

- Reload before recording; do the checkout click only once (it marks
  funds as raised in the demo pool).
- Keep “simulated” labels in frame during checkout and recurring toggle.
- If a number on screen differs from the script, trust the screen and
  re-record that segment — script assumes Omar 60 / Milo 46 / Shadow 41.
