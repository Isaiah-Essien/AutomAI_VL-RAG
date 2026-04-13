**Extended Abstract:**

**Vector-Free Retrieval for Grounded Longitudinal Large Language Model Generation: A Deterministic Salience Pipeline for High-Stakes Summarization of Clinical Data.**

Hospitals and other care settings increasingly rely on electronic health record systems to store and retrieve longitudinal patient data, with national surveys showing continued growth in digital adoption and efforts to support continuity of care across visits. As records span years of clinical notes, manually reviewing charts to reconstruct a patient's trajectory becomes time-intensive. Time-and-motion studies and electronic health record log analyses in primary care and hospital settings show that documentation, inbox management, and chart review consume a substantial portion of the clinical day, in some cases matching or exceeding the time spent in direct patient care. This creates a strong need for scalable summarization.

Large language models can compress long clinical histories more efficiently than exhaustive human review, but their use in high-stakes settings remains limited by hallucination, where claims are not grounded in the record, and misses, where salient events are omitted. Embedding-based retrieval augmented generation improves access to relevant text, but often reduces interpretability and weakens stable audit trails, while introducing infrastructure and index maintenance costs. These tradeoffs are especially problematic in settings where decisions must remain traceable, including African clinical workflows.

This work proposes a vector-free, deterministic retrieval approach for grounded longitudinal summarization. Salience is derived only from the authentic record using catalogue and rule-based matching, safeguarding signals, structured flags, and recent context windows, ensuring that no new clinical facts are introduced before synthesis. A data profiling step encodes coverage and determines a dynamic word band. Context windowing allows structured evidence and raw notes to fit within model limits, while generation is constrained to a single length adjustment step. Sentence-to-row alignment produces grouped citations that support auditability.

Validation is conducted in three stages: automated unit and integration checks for grounding and citation consistency; systematic batch evaluation using a rubric scored by a large language model judge for factual credibility and citation quality against source evidence; and independent clinician review. On the evaluation cohort, the pipeline achieved zero hallucination, with no unsupported claims relative to the record, a readability, and credibility score of 9.7 and 9.6 over 10, respectively, and up to 97% salient event recall. Clinician assessments were consistent with these findings, and performance remained stable across both personally identifiable information redacted data and full unredacted clinical notes. Overall, this work advances trustworthy, privacy-conscious, and deployable artificial intelligence for longitudinal clinical records in high-stakes settings.

**Literature Review:**

What to cover (literature review)

Cover four tight themes: (1) longitudinal clinical / EHR summarization and why long records are hard, (2) LLMs on clinical text and failure modes (hallucination, omission, evaluation), (3) RAG and alternatives (embedding retrieval vs sparse/structured / non-embedding), (4) trustworthy and privacy-aware clinical NLP (auditability, redaction, deployment).

How it fits the template

DLI uses the IJCAI PDF style (Author’s Kit). There is no special “literature review” section name: put it under Related Research (or Background \+ Related Research if the template allows two sections). It is part of the main text page count (7–10 pages, excluding references and appendix). Aim for \~1.5–2 pages of related Research so Method and Evaluation stay the bulk. Use the template’s normal section numbering and citation style; double-blind rules apply to citations of your own prior Research.

	  
**RAG and Alternatives (embedding retrieval vs sparse/structured / non-embedding)**

1. Lessons learned on information retrieval in electronic health records: a comparison of embedding models and pooling strategies : [https://arxiv.org/pdf/2409.15163](https://arxiv.org/pdf/2409.15163)	  
2. Retrieval-Augmented Generation (RAG) in Healthcare: A Comprehensive Review : [https://www.mdpi.com/2673-2688/6/9/226](https://www.mdpi.com/2673-2688/6/9/226)	  
3. EHR-RAG: Bridging Long-Horizon Structured Electronic Health Records and Large Language Models via Enhanced Retrieval-Augmented Generation : [https://arxiv.org/pdf/2601.21340v1](https://arxiv.org/pdf/2601.21340v1)	  
4. CLI-RAG: A Retrieval-Augmented FrameResearch for Clinically Structured and Context Aware Text Generation with LLMs : [https://arxiv.org/pdf/2507.06715v1](https://arxiv.org/pdf/2507.06715v1)	

**Trustworthy and Privacy-Aware Clinical NLP (Auditability, Redaction, Deployment)**

1. Privacy preserving strategies for electronic health records in the era of large language models : [https://www.nature.com/articles/s41746-025-01429-0](https://www.nature.com/articles/s41746-025-01429-0)	  
2. Natural Language Processing Technologies for Public Health in Africa: Scoping Review : [https://www.jmir.org/2025/1/e68720](https://www.jmir.org/2025/1/e68720)	  
3. An auditable and source-verified frameResearch for clinical AI decision support: integrating retrieval-augmented generation with data provenance : [https://www.frontiersin.org/journals/artificial-intelligence/articles/10.3389/frai.2026.1737532/full](https://www.frontiersin.org/journals/artificial-intelligence/articles/10.3389/frai.2026.1737532/full)	  
4. A Comprehensive Survey on the Trustworthiness of Large Language Models in Healthcare : [https://aclanthology.org/2025.findings-emnlp.356.pdf](https://aclanthology.org/2025.findings-emnlp.356.pdf)	  
5. Natural Language Processing for Enterprise-scale De-identification of Protected Health Information in Clinical Notes : [https://pmc.ncbi.nlm.nih.gov/articles/PMC9285160/](https://pmc.ncbi.nlm.nih.gov/articles/PMC9285160/)	

**FINAL FINDINGS:**  
**Longitudinal Clinical / Ehr Summarization And Why Long Records Are Hard**

1. CLIN-SUMM: Temporal Summarization of Longitudinal Clinical Notes : [https://www.medrxiv.org/content/10.64898/2025.11.28.25341233v1.full.pdf](https://www.medrxiv.org/content/10.64898/2025.11.28.25341233v1.full.pdf)  
   **Abstract:**  
   This paper presents a tool called CLIN-SUMM that uses an AI language model to shrink long, multi-visit patient records into short, date-organized summaries  
     
   **Methodology and Findings:**  
   The tool uses a two-step process: it first writes a summary of the patient's initial visit, and then uses a second prompt to only add "new" information from later visits. To save time and stay within the AI's limits, it skips over notes that are nearly identical (using a math filter) and only looks at a rolling window of recent notes. It successfully reduced text by 85% and helped predict dementia, but the AI still made up facts (hallucinated) about 4% of the time  
     
   **How it relates to our Research:**  
   This paper attempts to solve the time-intensive challenge of reviewing longitudinal clinical notes by creating scalable, token-efficient summaries. It also uses a context-windowing strategy to ensure long clinical histories fit within model limits without exceeding API constraints  
   **What it Lacks and Where our Research come in:**  
   Their solution reduces hallucinations through low temperature decoding but it still exhibits nearly 4% hallucination rate, like inferring diagnoses that were never explicitly documented or misinterpreting lab values. It relies on the LLM’s generative capabilities to identify original content, lacking a strict mechanism for auditability. **Our research** steps in by replacing this generative filtering with a vector-free, deterministic retrieval approach using catalogue and rule-based matching, which guarantees that no new clinical facts are introduced, achieving zero hallucinations and providing grouped citations for stable auditability.   
     
2. A Meta-Evaluation of Faithfulness Metrics for Long-Form Hospital-Course Summarization : [https://arxiv.org/pdf/2303.03948](https://arxiv.org/pdf/2303.03948)	  
   **Abstract:** The paper tests how well current automatic grading tools (metrics) can measure the accuracy of AI-generated hospital summaries compared to what human doctors think  
     
   **Methodology and Findings:**   
   Researchers had doctors grade AI-generated summaries for mistakes, missing details, and made-up facts. They found that standard automatic grading tools are flawed because they give high scores to AI simply for copying exact words from the source. The study proved that these tools only work well if they evaluate one sentence at a time against a very small, highly relevant piece of the original text  
     
   **How it relates to our Research:**   
   It highlights the exact problems our pipeline is built to fix, which is AI making up facts or missing important details. It also perfectly supports our approach of matching and evaluating AI output sentence-by-sentence.  
     
   **What it Lacks and Where our Research comes in:**  
   This paper only points out the flaws in current AI generation and grading, and it does not offer a new system to fix the AI models so they stop making these mistakes. In our research, we force our system to align every generated sentence directly to the original record, creating the exact "minimal source context" this paper says is needed for trustworthy summaries  
     
3. SPEER: Sentence-Level Planning of Long Clinical Summaries via Embedded Entity Retrieval : [https://arxiv.org/pdf/2401.02369](https://arxiv.org/pdf/2401.02369)  
   **Abstract:**   
   Introduces SPEER, a method that separates the process of picking important medical facts from the process of writing the final summary to make the AI more accurate.  
     
   **Methodology and Findings:**  
   The researchers trained a smaller, separate AI model to act like a highlighter, picking out important medical terms in the text. They marked these terms with special brackets, then, they told the main AI to "retrieve" these bracketed terms sentence-by-sentence as a plan before writing the actual summary. This guided approach significantly improved the coverage of important facts and reduced hallucinations  
     
   **How it relates to our Research:**  
   SPEER proves a core idea of our work: you must separate content selection (picking the facts) from generation (writing the summary) to get accurate clinical notes.  
     
   **What it Lacks and Where our Research Comes in:**  
   SPEER uses a complex neural network to pick out the important facts, which is expensive to maintain, acts like a "black box," and still allows for some hallucinations. Our research replaces their complex neural network with simple, rule-based matching. This avoids extra infrastructure costs and entirely eliminates hallucinations while providing a clear, sentence-by-sentence audit trail.

4. Large Language Models with Temporal Reasoning for Longitudinal Clinical Summarization and Prediction: [https://arxiv.org/pdf/2501.18724](https://arxiv.org/pdf/2501.18724)  
   **Abstract:**  
   Tests how well current AI models and Retrieval-Augmented Generation (RAG) handle long patient histories that mix both text notes and structured data (like lab results) over time.  
     
   **Methodology and Findings:**   
   Researchers tested various AI models on tasks like predicting diagnoses and writing daily progress notes. They found that simply giving the AI larger amounts of text doesn't help it reason better. Furthermore, while standard RAG helps reduce hallucinations slightly, it makes the AI struggle to understand the timeline of events. The AI couldn't follow patient progress properly because RAG mixes up when things had occurred.  
     
   **How it Relates to our Research:**  
   It validates our belief that standard RAG and basic AI models are just not good enough for clinical settings because they cannot handle timelines or mix charts with text notes properly.  
     
   **What it Lacks and Where our Research Comes in:**   
   It proves that standard RAG breaks down the patient's timeline, but it doesn't offer a better system to fix the problem. Our research fixes this by using a "vector-free" retrieval approach. Instead of scrambling the text with standard RAG, we use dynamic word bands and structured flags that keep patient events in their exact chronological order before the AI even starts writing.  
     
   

**LLMs on Clinical Text and failure modes (hallucination, omission, evaluation)**

1. A framework to assess clinical safety and hallucination rates of LLMs for medical text summarisation : [https://www.nature.com/articles/s41746-025-01670-7](https://www.nature.com/articles/s41746-025-01670-7)  
   **Abstract:**   
   This paper presents a framework to measure and categorize how often AI models hallucinate or omit important details when generating clinical documentation. The authors built an evaluation platform called CREOLA and emphasized that the fidelity between AI outputs and ground truth information is vital to prevent miscommunications that could compromise patient safety  
     
   **Methodology and Findings:**  
   The researchers ran 18 different experiments using the GPT-4 model to summarize primary care transcripts. A team of doctors manually reviewed over 12,000 AI-generated sentences to check for accuracy. They found that the AI left out important information, about 3.45% of the time and hallucinated 1.47% of the time. While omissions were more common, hallucinations were far more likely to be classified as "major" risks that could directly harm patient care. Through trial and error, they found that giving the AI highly structured prompts (like asking it to output in strict data formats and giving it a strict set of writing rules) eliminated major omissions and dropped hallucinations significantly.  
     
   **How it relates to our Research:**  
   It directly validates our premise that AI mistakes in healthcare are "high-stakes." It proves that hallucinations often directly contradict a patient's history (such as incorrectly negating a symptom), which can lead to severe downstream clinical harm. Furthermore, their reliance on a structured evaluation process involving actual clinicians to check for factual accuracy closely mirrors our own clinician review validation stage  
     
   **What it Lacks and Where our Research come in:**  
   This research relies on manual clinician reviews and prompt engineering to reduce error rates, but it does not completely eliminate them. They acknowledge that relying on human annotators to check large amounts of AI data is expensive and ultimately unsustainable. Our research fills this massive gap. Instead of just trying to lower the error rate through prompt tweaks, our vector-free, deterministic retrieval approach physically prevents the AI from introducing new clinical facts before synthesis. This allows our method to achieve zero hallucinations and provides a perfect, row-by-row audit trail that this paper's methodology simply cannot offer.  
     
2. Current and future state of evaluation of large language models for medical summarization tasks : [https://www.nature.com/articles/s44401-024-00011-2](https://www.nature.com/articles/s44401-024-00011-2)  
   **Abstract:**  
   It reviews how the medical field currently evaluates AI-generated text and points out the severe resource constraints of relying purely on human experts. To solve this, the authors propose a future direction: using advanced LLMs to act as automated "judges" to evaluate the outputs of other models, mimicking human expert judgment  
     
   **Methodology and Findings:**  
   The authors conducted a comprehensive literature review of human and automated evaluation frameworks for clinical tasks. They found that traditional automated metrics (like BLEU or ROUGE) are insufficient for judging complex medical summaries because they rely on surface-level word matching and fail to capture clinical reasoning, medical relevance, or factual accuracy. They conclude that training an AI to act as an evaluator is the most promising path forward, as it can efficiently identify hallucinations and omissions without the labor-intensive bottleneck of human review  
     
   **How it relates to our Research:**  
   It provides the exact theoretical and academic backing for the evaluation methodology we chose for our study. In our research, we are using a "large language model judge for factual credibility and citation quality" alongside independent clinician review. This paper proves to our readers that our choice to use an AI judge is not a shortcut, but rather, a necessary advancement required to evaluate complex clinical texts at scale  
     
   **What it Lacks and Where our Research come in:**  
   This is a review paper focused strictly on evaluation methods; it does not propose a new system to actually generate safe, grounded summaries. It highlights the difficulty of evaluating abstract medical text, but it doesn't solve the root cause of why AI makes generation mistakes in the first place. Our research comes in by taking their theoretical recommendation, which is an LLM-as-a-judge evaluation framework, and successfully apply it to validate our brand-new summarization architecture. We are solving the text generation problem they describe while proving our success using the exact evaluation methods they advocate for.  
     
     
3. Adapted large language models can outperform medical experts in clinical text summarization : [https://arxiv.org/pdf/2309.07430](https://arxiv.org/pdf/2309.07430)  
   **Abstract:**  
   This study tested whether customized AI models could do a better job summarizing clinical texts than actual human medical experts. They found that, in a majority of cases, summaries generated by top-tier AI models were equivalent to or preferred over those written by human physicians  
     
   **Methodology and Findings:**  
   The researchers tested eight different LLMs on clinical summarization tasks, including radiology reports, progress notes, and doctor-patient dialogue  
   . In a blinded clinical reader study with ten physicians, the best model (GPT-4 using in-context learning) was rated significantly higher in completeness, correctness, and conciseness than human medical experts. The study noted that the AI actually hallucinated less frequently (5% of the time) than medical experts fabricated information (12% of the time)  
     
   **How it relates to our Research:**  
   This paper strongly backs up the foundational motivation in our research summary: manually reviewing charts is a massive burden, and AI can compress long clinical histories efficiently. It proves to our audience that AI has the sheer capability to summarize medical texts at or above an expert level, validating the premise of our project  
     
   **What it Lacks and Where our Research come in:**  
   While the AI in this study performed better than humans, it still fabricated information 5% of the time. In a high-stakes clinical setting, a 5% hallucination rate is still a massive liability. Standard adaptation techniques, like the in-context learning used in their best model, still leave room for the AI to guess or invent facts. Our research steps in to fix this exact vulnerability. Instead of relying on standard prompting that allows the AI to invent facts, our deterministic retrieval approach strictly derives salience only from the authentic record. By doing this, we drop the hallucination rate down to the absolute zero percent needed for true, deployable clinical trust.  
 


4. Medical Hallucination in Foundation Models and Their Impact on Healthcare : [https://arxiv.org/pdf/2503.05777v2](https://arxiv.org/pdf/2503.05777v2)  
   **Abstract:**  
   investigates why AI models hallucinate in medicine, defining these errors as reasoning-driven failures rather than just knowledge deficits. By evaluating 11 foundation models and surveying 70 clinicians, they highlight that even medical-specialized models struggle with dangerous logical errors, emphasizing the severe real-world impact of AI misinformation  
     
   **Methodology and Findings:**  
   The researchers tested both general-purpose and medical-specialized models across various medical reasoning tasks. They surprisingly found that advanced general-purpose models (like Gemini-2.5 Pro) achieved high hallucination resistance (up to 97.9% with chain-of-thought prompting), whereas medical-specialized models struggled significantly despite their domain-specific training. In their global survey of clinicians, 91.8% reported encountering AI medical hallucinations, and 84.7% believed these errors were capable of causing patient harm. Importantly, they also noted that Retrieval-Augmented Generation (RAG) can act as a source of error if the retrieved documents conflict with the model's internal memory  
     
   **How it Relates to Our Research:**  
   It perfectly highlights the exact problems with current Retrieval-Augmented Generation (RAG) systems. We point out that standard embedding-based RAG often reduces interpretability and introduces infrastructure costs; this paper provides hard evidence that RAG can also induce conflict and hallucination. Furthermore, their survey data proves our claim that AI implementation in African clinical workflows and other high-stakes settings requires absolute traceability to prevent harm  
     
   **What it Lacks and Where our Research comes in:**  
   This paper excels at diagnosing the root causes of medical hallucinations and highlighting the flaws in standard RAG implementations, but it does not offer a foolproof technological architecture to physically stop them. It states that standard RAG and domain fine-tuning are flawed but essentially stops there. Our research provides the exact solution they are looking for. By abandoning flawed semantic vector searches in favour of a vector-free, deterministic retrieval system, we bypass the RAG vulnerabilities this paper warns about. Our method guarantees grounded facts and a stable audit trail, ultimately solving the complex reasoning-driven hallucinations that this paper identifies.   
   

**RAG and Alternatives (embedding retrieval vs sparse/structured / non-embedding)**

1. Lessons learned on information retrieval in electronic health records: a comparison of embedding models and pooling strategies : [https://arxiv.org/pdf/2409.15163](https://arxiv.org/pdf/2409.15163)	  
   **Abstract:**  
   This paper researches on how different embedding models and pooling methods impact information retrieval within electronic health records. The authors test various models to see which configurations perform best for tasks like finding primary diagnoses, surgical procedures, and antibiotic medications in dense clinical notes.  
     
   **Methodology and Findings:**  
   The authors evaluated seven different embedding models, which included both general-domain models and specialized medical models. They tested these using data from the publicly available MIMIC-III database and a private university hospital dataset, segmenting the clinical notes into manageable chunks. Surprisingly, they found that a smaller, general-domain model called BGE consistently outperformed the specialized medical models. They also discovered that retrieval performance varied drastically depending on how the user queries were phrased and the specific dataset being used  
     
   **How it relates to our Research:**  
   It validates a major premise of our work by showing just how unpredictable embedding-based retrieval systems can be. The fact that a general model beat medical-specific models, and that slight changes in query phrasing radically altered the results, proves that embedding models are not always stable or reliable for clinical use. The authors also note the high cost and permanence of creating vector databases for these embeddings, which aligns with our motivation to reduce infrastructure costs  
     
   **What it Lacks and Where our Research come in:**  
   The authors focus entirely on optimizing dense vector embeddings and pooling strategies to slightly improve retrieval metrics. They do not consider moving away from vector embeddings altogether. Our research takes a different path by introducing a vector-free approach. By using deterministic, rule-based matching and structured flags, our system eliminates the unpredictable variance they observed with different embedding models. Our approach also completely removes the need to build and maintain expensive vector databases, making it much more deployable in resource-constrained environments like African clinical workflows.  
     
     
2. Retrieval-Augmented Generation (RAG) in Healthcare: A Comprehensive Review : [https://www.mdpi.com/2673-2688/6/9/226](https://www.mdpi.com/2673-2688/6/9/226) \[This is a review paper and can just complement our research. We may remove it if review papers aren’t really necessary\]  
   **Abstract:**   
   This paper shows a systematic review of thirty peer-reviewed studies on the use of Retrieval-Augmented Generation in healthcare. It focuses on the most promising applications of this technology, such as diagnostic support, summarizing electronic health records, and medical question answering. It also examines different system architectures, including naive, advanced, and modular setups  
     
   **Methodology and Findings:**  
   The researchers conducted a highly structured literature review using major databases like PubMed and IEEE Xplore, strictly selecting papers that apply RAG in clinical domains. They found that while RAG helps reduce hallucinations compared to standalone large language models, deploying it in healthcare faces many technical challenges. These challenges include retrieval noise where the system pulls irrelevant information, domain shift, slow response times during emergencies, and limited explainability. They also emphasize that standard natural language processing metrics are insufficient for the medical field, highlighting the need for clinical-specific evaluation tools like FactScore to ensure factual alignment  
     
   **How it relates to our Research:**  
   It outlines the exact problems we are trying to solve. Specifically, it confirms that current embedding-based retrieval methods suffer from limited explainability, retrieval noise, and complex infrastructure requirements. It proves that there is a massive need for highly factual, grounded, and traceable systems in high-stakes clinical settings, which is exactly what our project targets  
     
   **What it Lacks and Where our Research come in:**  
   Because this is a review paper, it only outlines the challenges of RAG in healthcare rather than proposing a new functional solution to fix them. It clearly points out that current systems lack transparency and fail to provide explicit source attribution, which undermines clinician trust. Our research fills this exact gap by proposing a vector-free, deterministic retrieval approach. Because our method uses catalogue and rule-based matching instead of dense embeddings, it completely bypasses the retrieval noise and explainability issues they identified. Furthermore, our sentence-to-row alignment generates grouped citations to guarantee the full auditability that this paper notes is currently missing.  
     
3. CLI-RAG: A Retrieval-Augmented FrameResearch for Clinically Structured and Context Aware Text Generation with LLMs : [https://arxiv.org/pdf/2507.06715v1](https://arxiv.org/pdf/2507.06715v1)  
   **Abstract:**  
   Introduces CLI-RAG, a domain-specific framework designed to generate structured clinical progress notes from disorganized electronic health records. It uses a dual-stage retrieval mechanism to identify relevant information across multiple types of clinical notes to recreate patient trajectories.  
     
   **Methodology and Findings:**  
   Developed a system that uses hierarchical chunking to preserve the original structure and headers of clinical documents rather than slicing them randomly. They applied a global retrieval step to find relevant note types using predefined questions, followed by a local retrieval step to extract specific details. Their system uses a hybrid scoring approach that combines exact word matching with embedding-based semantic similarity. Testing on the MIMIC-III dataset, they successfully generated SOAP-format progress notes that achieved high temporal and semantic alignment, even outperforming notes authored by actual clinicians in some metrics  
     
   **How it relates to our Research:**  
   It shares our exact goal of creating structured, grounded clinical summaries from longitudinal electronic health records. Like our research, they recognize that standard RAG methods fail because they ignore the unique structure of clinical notes. Their use of chunking based on section headers and adding metadata to retrieved chunks aligns closely with our focus on using structured flags and maintaining context windows to keep the data grounded  
     
   **What it Lacks and Where our Research come in:**  
   Although CLI-RAG respects document structure, it still relies heavily on vector embeddings and dense similarity search, which introduces infrastructure costs and the potential for semantic errors. Furthermore, while they include metadata for interpretability, their system does not offer the exact sentence-to-row alignment needed for a rigorous audit trail. Our research improves upon this by completely discarding vector-based retrieval. Our approach ensures zero hallucination without the overhead of maintaining a vector index, and our strict sentence-to-row alignment guarantees absolute traceability for every generated claim.

4. EHR-RAG: Bridging Long-Horizon Structured Electronic Health Records and Large Language Models via Enhanced Retrieval-Augmented Generation : [https://arxiv.org/pdf/2601.21340v1](https://arxiv.org/pdf/2601.21340v1)[1](https://arxiv.org/pdf/2507.06715v1)  
   **Abstract:**  
   It presents EHR-RAG, a framework created to help large language models accurately interpret long histories of structured electronic health records and addresses the limits of typical LLM context windows by using specialized retrieval methods to preserve clinical structures and temporal dynamics that are normally lost in standard RAG pipelines  
     
   **Methodology and Findings:**  
   They designed a system with three main components: an event and time-aware retrieval module, an adaptive iterative retrieval process, and a dual-path reasoning system. They explicitly separated numeric events from textual events because standard dense embeddings struggle to understand exact numerical values. They also used a U-shaped temporal scoring method to prioritize both very recent events and early historical events. Testing on four predictive tasks, their framework consistently outperformed baseline models, proving that capturing temporal and structured dynamics vastly improves clinical predictions  
     
   **How it relates to our Research:**  
   Strongly reinforces our argument that treating all clinical events with standard dense embeddings is a flawed approach, especially for numeric and structured data. They clearly note that embedding models are insensitive to precise numerical values, which perfectly justifies our choice to use deterministic, rule-based matching to safeguard clinical signals. We both aim to solve the problem of processing long, complex clinical histories that easily exceed normal context limits  
     
   **What it Lacks and Where our Research come in:**  
   To solve the limitations of standard RAG, the authors designed a highly complex system involving multiple retrieval passes, U-shaped temporal scoring algorithms, and dense embedding models combined with LLM reranking. This requires significant computational power and infrastructure, which contradicts the need for simple, deployable solutions in lower-resource environments. Our research offers a much leaner alternative. By using a vector-free, rule-based approach and a dynamic word band, our system achieves grounded longitudinal summarization and exact citation alignment without the massive infrastructure and maintenance costs required by their complex hybrid retrieval network.  
     
     
   

**Trustworthy and Privacy-Aware Clinical NLP (Auditability, Redaction, Deployment)**

1. An auditable and source-verified frameResearch for clinical AI decision support: integrating retrieval-augmented generation with data provenance : [https://www.frontiersin.org/journals/artificial-intelligence/articles/10.3389/frai.2026.1737532/full](https://www.frontiersin.org/journals/artificial-intelligence/articles/10.3389/frai.2026.1737532/full)  
   **Abstract:**  
   It presents a conceptual framework for using artificial intelligence in clinical decision support systems. The authors focus on making these systems transparent and verifiable to build trust among healthcare providers. They propose an architecture that links generated medical recommendations directly to peer-reviewed sources while using a secure audit log to record all system inputs and reasoning steps  
     
   **Methodology and Findings:**  
   The researchers did not build a working prototype. Instead, they designed a theoretical system architecture with three main components. These components include a curated medical knowledge base, a retrieval-augmented reasoning engine that adds exact citations to the output, and an audit logging interface powered by distributed ledger technology. Through a literature review, they found that clinicians are highly hesitant to trust opaque algorithms. They concluded that clinical artificial intelligence must explicitly cite medical guidelines and provide a tamper-evident trail of how a decision was made to ensure accountability  
     
   **How it relates to our Research:**  
   It strongly emphasizes that clinical artificial intelligence must be transparent, source-verified, and fully auditable. The authors specifically highlight the dangers of model hallucinations and the critical need to anchor probabilistic model behavior to a deterministic evidence base. This aligns perfectly with our goal to create grounded longitudinal summarizations that maintain stable audit trails for clinical workflows  
     
   **What it Lacks and Where our Research come in:**  
   The biggest limitation of this paper is that it is purely conceptual. The authors propose a complex system relying on external medical literature and blockchain-like ledgers, but they have not implemented or tested it with real patient data. Our research comes in by actually building and validating a functional pipeline. Instead of relying on external guidelines or computationally heavy ledgers, we propose a deterministic retrieval approach that works directly on the patient's authentic record. We also provide empirical results that show zero hallucination, which moves our work beyond their theoretical design.  
     
2. Natural Language Processing Technologies for Public Health in Africa: Scoping Review : [https://www.jmir.org/2025/1/e68720](https://www.jmir.org/2025/1/e68720)  
   **Abstract:**  
   This scoping review maps the current landscape of natural language processing technologies used for public health across Africa. The researchers examine what specific public health needs are being met, the local languages covered, the deployment stages of these tools, and their measurable impact on health outcomes.  
     
   **Methodology and Findings:**  
   The authors conducted a systematic search across academic databases and gray literature, analyzing 54 studies published up to late 2024\. They found that most natural language processing technologies in Africa are still in the early prototype phase, with only one fully deployed chatbot currently in use. They also discovered a major gap in language coverage. Most tools focus heavily on English or Arabic, while completely neglecting the vast majority of indigenous African languages. Finally, they found that very few studies actually evaluate the real-world health impact or clinical reliability of these technologies  
     
   **How it relates to our Research:**  
   It supports our focus on African clinical workflows and highlights the urgent need for scalable and deployable artificial intelligence solutions in resource-constrained environments. The paper also points out that rigorous evaluation of technical performance is crucial before these systems can be integrated into real clinical settings. This strongly justifies our rigorous three-stage validation process, which includes unit checks, large language model judging, and independent clinician review.  
     
   **What it Lacks and Where our Research come in:**  
   This review mostly focuses on conversational agents, public health chatbots, and social media sentiment analysis tools. It lacks any focus on the specific clinical problem of summarizing longitudinal electronic health records. Our research fills this gap. We address the specific need for scalable chart review and patient trajectory reconstruction, providing a tool tailored for high-stakes clinical decision-making rather than general public health messaging.  
     
3. Privacy preserving strategies for electronic health records in the era of large language models : [https://www.nature.com/articles/s41746-025-01429-0](https://www.nature.com/articles/s41746-025-01429-0)  
   **Abstract:**  
   It discusses the privacy challenges that arise when using large language models to analyze electronic health records. It reviews various strategies to mitigate the risk of patient re-identification while staying compliant with national data protection regulations like HIPAA and GDPR  
     
     
   **Methodology and Findings:**  
   The authors conceptually review several technical approaches to safeguard sensitive health information. They explore methods such as differential privacy, federated learning, synthetic data generation, and the local deployment of lightweight models. They note that unstructured clinical notes are much harder to process and de-identify than structured data. They find that replacing sensitive details with surrogate placeholders helps protect privacy, but this can negatively impact data utility if the downstream task requires high granularity. They conclude that organizations must carefully balance the trade-off between data utility and privacy risks based on the specific clinical task  
     
   **How it relates to our Research:**  
   This paper is highly relevant to our focus on creating a privacy-conscious system. The authors point out the complexities of dealing with unstructured clinical histories, which is the exact type of data we are summarizing. Their discussion on the importance of maintaining privacy without losing the temporal sequence of a patient's history aligns with our goal of accurately tracking longitudinal patient trajectories  
     
   **What it Lacks and Where our Research come in:**  
   Even though it provides an excellent overview of privacy strategies, it focuses broadly on the secondary use of data for research rather than real-time clinical summarization to aid direct patient care. It also treats de-identification primarily as a separate preprocessing step. Our research comes in by directly integrating privacy consciousness into the summarization pipeline itself. We validate our model's performance on both redacted and unredacted clinical notes, proving that our deterministic retrieval method remains stable and effective regardless of personal information removal.  
     
     
4. A Comprehensive Survey on the Trustworthiness of Large Language Models in Healthcare : [https://aclanthology.org/2025.findings-emnlp.356.pdf](https://aclanthology.org/2025.findings-emnlp.356.pdf)	  
   **Abstract:**  
   The survey provides a detailed review of the trustworthiness of large language models in healthcare settings. It examines current methodologies and benchmarks aimed at mitigating risks across six key dimensions: truthfulness, privacy, safety, robustness, fairness, and explainability  
     
   **Methodology and Findings:**  
   The researchers reviewed 62 recent papers and analyzed how different studies address trust gaps. They found that while methods like self-reflection and fact-checking can reduce hallucinations, they struggle to scale or generalize for long clinical contexts. They also noted that standard embedding-based retrieval systems often suffer from noisy retrieval and reduce clinical safety. Furthermore, they highlight that smaller open-source models are attractive for privacy and cost reasons but often struggle with higher hallucination rates and weaker safety alignment  
     
   **How it relates to our Research:**  
   It thoroughly grounds the exact problem we are trying to solve. It confirms that hallucinations and a lack of explainability are major barriers to deploying language models in high-stakes clinical settings. The authors explicitly state that improving truthfulness requires hybrid pipelines and that current methods fail on long-form clinical contexts. This directly motivates our vector-free, rule-based matching approach designed to handle years of clinical notes  
     
   **What it Lacks and Where our Research come in:**  
   The survey identifies the exact problems we are tackling but notes that current solutions in the field are fragmented, lack clinical realism, and rely too heavily on black-box attribution tools that lack clinical validity. The survey points out a massive gap in reliable and scalable methods for long-context clinical reasoning. Our research comes in by providing a concrete, deployable solution to this exact problem. We bypass the flaws of embedding-based retrieval by using a deterministic, vector-free approach that ensures zero hallucination and provides clear sentence-to-row alignment for perfect auditability.

**INTRODUCTION PAPERS:**

1. Large Language Models with Temporal Reasoning for Longitudinal Clinical Summarization and Prediction → \[[Link](#bookmark=id.1r5c6q8v9149)\]  
2. Adapted Large Language Models Can Outperform Medical Experts in Clinical Text Summarization → \[[Link](#bookmark=id.qry9queokad7)\]  
3. A Framework to Assess Clinical Safety and Hallucination Rates of LLMs → \[[Link](#bookmark=id.gdilja3yp895)\]  
4. Medical Hallucination in Foundation Models and Their Impact on Healthcare → \[[Link](#bookmark=id.4hnd5qwga4cj)\]  
5. A Meta-Evaluation of Faithfulness Metrics for Long-Form Hospital-Course Summarization → \[[Link](#bookmark=id.ij1djuez1y6p)\]  
6. Current and Future State of Evaluation of large language models for Medical Summarization Tasks → \[[Link](#bookmark=id.ecsf217kzqwa)\]  
7. Lessons Learned on Information Retrieval in electronic health records: Embedding Models and Pooling Strategies → \[[Link](#bookmark=id.b30layu9y5h0)\]  
8. Natural Language Processing Technologies for Public Health in Africa (JMIR 2025\) → \[[Link](#bookmark=id.fi67nqorc59)\]  
9. Privacy Preserving Strategies for Electronic Health Records in the Era of Large Language Models → \[[Link](#bookmark=id.ecl23ew8jksh)\]  
   

**RELATED WORK PAPERS:**

1. CLIN-SUMM: Temporal Summarization of Longitudinal Clinical Note → \[[Link](#bookmark=id.q04mvty73y0m)\]  
2. SPEER: Sentence-Level Planning of Long Clinical Summaries via Embedded Entity Retrieval → \[[Link](#bookmark=id.nkh6951cwchy)\]  
3. CLI-RAG: A Retrieval-Augmented Framework for Clinically Structured and Context Aware Text Generation with LLMs → \[[Link](#bookmark=id.2bbleovg92u6)\]  
4. EHR-RAG: Bridging Long-Horizon Structured Electronic Health Records and Large Language Models via Enhanced Retrieval-Augmented Generation → \[[Link](#bookmark=id.ny3yk4dr9ej8)\]  
5. Retrieval-Augmented Generation (RAG) in Healthcare: A Comprehensive Review → \[[Link](#bookmark=id.g5m4n8govrrt)\]  
6. An Auditable and Source-Verified Framework for Clinical AI Decision Support: Integrating Retrieval-Augmented Generation with Data Provenance → \[[Link](#bookmark=id.t5ss32csqrs7)\]  
7. A Comprehensive Survey on the Trustworthiness of Large Language Models in Healthcare → \[[Link](#bookmark=id.861lq6rfdfgf)\]

