# Four more updates left proof progress unresolved

Qwen3.5-4B trained on 512 answers to 64 distinct proof-strategy questions before the grading connection failed. The four batches averaged **1.26, 1.20, 1.80 and 0.90 points out of seven**. Each batch covered different questions. The run ended before another full pass, so we could not repeat the [earlier comparison on the same questions](STRATEGY_REPAIR_20261220.md).

Each question elicited eight answers. GPT-6 Luna compared each final answer with a hidden reference and rubric. Training skipped groups of eight zeros and groups with at least seven scores of five or higher. The first batch used 128 answers saved before this run. Of the next 48 questions, 43 were hard. Only **5 of their 344 answers** earned at least five points.

One auction problem asked for high revenue with independent bids and bounded revenue with pairwise independent bids. The prompt specified “The mechanism must be identical under the two distributions.” Qwen proposed uniform bids on $[0, M]$ and wrote “We choose $M = 2n$.” It earned **2/7** for recognizing the dependence issue and correctly calculating the virtual value $2x-2n$.

That calculation also rules out the proposal. A bid of at least $n$ guarantees a sale for at least $n$. One fixed bidder clears that threshold half the time, regardless of dependence. Expected revenue must therefore reach at least $n/2$.

We randomly sampled this answer from 61 nonempty hard answers scoring at least two in the last two batches. It illustrates partial credit. This single training run cannot establish a plateau or improvement on unseen problems. The [verified checkpoint](evidence/strategy_transport_closure_20261220.json) preserves all four updates.

<details>
<summary>Training examples and scoring checks</summary>

The auction group scored 0, 2, 2, 2, 0, 3, 1 and 0 in sample order. The selected answer was third. Open the [formatted prompt and answer](https://console.cloud.google.com/storage/browser/_details/cmu-gpucloud-geney/research-artifacts/miles/strategy-rl-bedrock-v4/raw/c95d7a485c83ce841abffe177e3fd3c2b86cd3afeeb5f968000878d9aedb24c9.tar?generation=1797820018168321) and [rubric decisions](https://console.cloud.google.com/storage/browser/_details/cmu-gpucloud-geney/research-artifacts/miles/strategy-rl-bedrock-v4/graded/315aa8a9689dca23c356abaa1192c0004e5eba1ce2a6976f9cc329df31e148e2.tar?generation=1797820052719444) in the private archive.

We also sampled one of ten hard answers with positive grades recovered after the connection failed. This answer earned 2/7 for matching the neighborhood counts of two graphs. Those same counts defeat its proposed method for distinguishing the graphs. Each refinement step sees only equal, adjacent or distinct nonadjacent vertex pairs with the same transition counts. This answer never entered training. Open the [formatted graph question and answer](https://console.cloud.google.com/storage/browser/_details/cmu-gpucloud-geney/research-artifacts/miles/strategy-rl-bedrock-v4/raw/9e527ff89cc495e804390fb41c1238a926a32b1ab906b1702457323c0a724b73.tar?generation=1797821737039033) and [rubric decisions](https://console.cloud.google.com/storage/browser/_details/cmu-gpucloud-geney/research-artifacts/miles/strategy-rl-bedrock-v4/graded/1feb466b1fbbb9df1db704660afebb24701dcc4f51c2fe3b30ccb4bd341f8257.tar?generation=1797821789029296).

Of 748 newly generated answers, 647 had locally recorded grades. We recovered 38 more original grades from cloud storage. The remaining 63 had no grade. None of these 101 answers entered training. The [training audit](evidence/strategy_transport_interruption_20261220.json) includes both examples, scores by difficulty, all four updates and the selection rules.

</details>
