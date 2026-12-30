# Demo video script (≤3 minutes)

Record the live demo (desktop or phone width both work). Keep cursor movements
slow; zoom browser to ~110%. Total narration ≈ 380 words ≈ 2:45 at a calm pace.

**[0:00–0:20] Hook — hero section**
“Donors fund the cutest shelter pets first. The senior, the large, the
black-coated and the special-needs pets wait — and waiting is what costs
shelters most. Furever Fund routes every micro-donation to the pets most
likely to be overlooked.”

**[0:20–0:55] The model — pet grid**
“Each pet gets a long-stay risk score from our model: the probability it's
still waiting after 90 days. Omar, ten years old, dark coat, one photo,
waiting 305 days — 60% risk. Coco the puppy — 7%. The model is
trained on 14,993 real PetFinder.my starter profiles — gradient boosting
reaches AUC 0.799 in cross-validation, exported to run entirely in your
browser, so inference costs nothing.”

**[0:55–1:35] Allocation — donation slider**
“Watch what happens when I give fifty dollars with the sponsor match on.
The allocation engine splits a hundred dollars by risk, urgency and unfunded
need — Omar, Shadow and Mei get most of it, with fairness caps so no pet
takes more than 35% and no shelter more than 55%. I can see exactly who my
money helps before I pay. Checkout is simulated in the prototype; in
production it settles to the verified shelter's account, earmarked per pet.”
*(Click simulated checkout, show impact card.)*
“And I get a shareable impact card naming the pets I helped.”

**[1:35–2:10] Fresh input — add-a-pet form**
“Judges can test fresh inputs. A shelter adds a pet…” *(submit the pre-filled
form)* “…and it's scored instantly and joins the allocation pool. No retraining,
no server call.”

**[2:10–2:40] Shelter dashboard**
“For shelters, the model also coaches: add three bright photos and Omar's
predicted risk drops from 60 to 53%. Sometimes the cheapest donation is a
better profile. Our A/B plan tests whether this actually shortens stays.”

**[2:40–3:00] Cost + close — cost calculator**
“Because the site is static and inference is client-side, infrastructure
costs about five cents per thousand active users, against roughly five
hundred forty dollars raised per thousand. Furever Fund: fund the overlooked
first. Thank you.”
