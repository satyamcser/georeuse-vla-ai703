# GeoReuse VLA, 7-minute speech script (deck v3)

About 860 spoken words at about 130 words per minute, plus a few seconds for the videos. Slide numbers refer to `GeoReuse_VLA_Final_Dec7_v3.pptx`. Slides 7 and 14 are optional and can be clicked past.

| # | Slide | Time | Cumulative |
|---:|---|---:|---:|
| 1 | Title | 0:15 | 0:15 |
| 2 | Motivation | 0:30 | 0:45 |
| 3 | Prior work | 0:30 | 1:15 |
| 4 | The gap | 0:25 | 1:40 |
| 5 | Architecture | 0:45 | 2:25 |
| 6 | What we contribute | 0:30 | 2:55 |
| 7 | Four questions | 0:10 | 3:05 |
| 8 | Q1 camera shift | 0:30 | 3:35 |
| 9 | Q1 videos | 0:20 | 3:55 |
| 10 | Q2 fresher cache | 0:25 | 4:20 |
| 11 | Q3 live 3-arm run | 0:35 | 4:55 |
| 12 | Q4 sweep | 0:30 | 5:25 |
| 13 | Recorded shift video | 0:20 | 5:45 |
| 14 | What we got | 0:15 | 6:00 |
| 15 | Novelty claimed vs achieved | 0:30 | 6:30 |
| 16 | Conclusion | 0:30 | 7:00 |

## 1. Title (0:15)
Good afternoon. I'm Satyam Mishra. My question is simple: can depth and camera pose make KV-cache reuse in a robot policy safer and faster? The short answer: geometry detects stale reuse very well, but on our benchmark it did not pay off.

## 2. Motivation (0:30)
A robot policy runs in a closed loop. Every query, OpenVLA-OFT turns two camera images into 512 visual tokens and runs a 7-billion-parameter decoder. That is about 165 milliseconds on an A6000. Look at the frames: the head camera barely changes between queries, so recomputing it is waste. The wrist camera changes every query. So reuse is the lever, and camera motion is the risk. Each query also produces eight actions, so a slow query delays the whole chunk.

## 3. Prior work (0:30)
VLA-Cache, at NeurIPS 2025, reuses keys and values of image patches that look static. Other work prunes tokens, compresses the KV cache, learns a caching policy from optical flow, or merges tokens using depth. The common gap: reuse is keyed by pixel position. None of them asks which 3D surface a cached token belongs to. Full references are in the backup slides.

## 4. The gap (0:25)
Here are two consecutive wrist frames. Each line shows where a surface moved. Pixel-keyed reuse assumes the same position still shows the same thing, and here almost nothing stays in place. Our hypothesis: key reuse by the 3D surface instead. If depth and pose say the surface is still visible, reuse it, even at a new token position. If not, recompute.

## 5. Architecture (0:45)
Per query, we capture RGB, depth, intrinsics and pose, tied to the cache epoch. We back-project to 3D, re-project into the cached camera, and map onto the 16 by 16 token grid. Depth must agree within 3 centimetres. Each token is then reused in place, transported from its old position, or recomputed. A wrist guard falls back to plain VLA-Cache when the wrist moves too much. The GPU moves the keys and values, and the decoder runs on the merged cache. Note that the overhead is on the CPU: 3.85 milliseconds for capture and 2.04 for the join.

## 6. What we contribute (0:30)
Four claims. Per-token validity from depth and pose. KV transport to the token where a surface now appears. A frame contract that ties geometry to the cache epoch. And a freshness ranking inside VLA-Cache's own budget. On the right is one real wrist decision: nothing reusable in place, 122 tokens to transport, 134 to recompute.

## 7. Four questions (0:10, optional)
We test four questions: is geometry valid, is reuse better, is it cheap, and does it change outcomes.

## 8. Q1 camera shift (0:30)
We shifted the head camera once and logged exactly which tokens VLA-Cache reused next. At 3 centimetres, 62 percent were geometry-unsafe; at 5, 65 percent; with no shift, zero. So geometry clearly detects stale reuse. These are VLA-Cache's real reuse sets, joined with geometry from the same query, not a projection. Yet every arm still succeeded. Detecting staleness is not the same as preventing failure.

## 9. Q1 videos (0:20)
On the left, every head-camera token VLA-Cache reused is green: 603 of 603 safe, all on the background. An earlier trace showed 4.4 percent unsafe only because upstream code compared each frame with itself. On the right, the wrist view, where surfaces move every query.

## 10. Q2 fresher cache (0:25)
At VLA-Cache's exact reuse budget, preferring fresher entries cut value error by 30 percent and key error by 31. The caveat: one episode, offline, and fidelity rather than success.

## 11. Q3 live 3-arm run (0:35)
Is it cheap enough? No. Live on one A6000, all three arms succeeded, but GeoReuse was 12.6 milliseconds per query slower than VLA-Cache. And VLA-Cache itself saved only 3.3 milliseconds over full inference. The host was heavily loaded, which hurts our CPU geometry most. On an idle host in October the gap was 2.39 milliseconds. Either way, there were only a few milliseconds to win, and our verified optimisations save only about 0.07 milliseconds per query.

## 12. Q4 sweep (0:30)
Does it change outcomes? We swept camera shifts up to 20 centimetres and a 10-degree yaw. Beyond 10 centimetres, every reused head-camera token was unsafe, and still every arm succeeded. The seeds replay identical rollouts, so each cell is four distinct episodes; pooled, 72 of 72, a Wilson interval of 95 to 100 percent. On this benchmark, stale reuse simply does not hurt.

## 13. Recorded shift video (0:20)
Here are three rollouts recorded yesterday: no shift, 20 centimetres, and 10 degrees. Every reused head-camera token is unsafe after the change, 99 of 99 and 77 of 77, and all three still finish the task.

## 14. What we got (0:15, optional)
This table collects every result, with conditions and sample sizes: component wins in green, the end-to-end losses in red.

## 15. Novelty claimed vs achieved (0:30)
Honestly: per-token validity and the frame contract are demonstrated; the frame contract even explained a 4.4 versus 0 percent discrepancy. KV transport and freshness are only partly shown. A speed-up or a success gain is not shown. The mechanism works; the payoff did not appear on this benchmark.

## 16. Conclusion (0:30)
To conclude: geometry detects stale reuse, but on LIBERO-Spatial stale reuse never cost success, and there were only milliseconds to save. Next are harder suites like LIBERO-Long and LIBERO-Plus, a faster capture path, and RoPE-correct transport. The lesson: before building a smarter cache, check that the baseline cache actually fails and that there is time left to save. Thank you, I'm happy to take questions.
