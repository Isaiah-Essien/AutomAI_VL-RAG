# Build Inference Mechanisms for Patient Notes (10 Years)

## Purpose
Implement inference mechanisms using daily patient notes (CSV, redacted) to minimize cost and token usage.

## Scope
- Use embeddings for 6-month intervals  
- Leverage vectorized data from daily notes dataset  
- Generate inferences per patient over 10 years

## Deliverables
1. Generate a maximum 3-line summary of each patient's care over 10 years.  
2. Classify risk levels every 6 months:  
   - **High risk:** Potentially needing long-term care (e.g., residential care).  
   - **Medium risk:** Potentially needing home support.  
   - **Low risk:** Potentially needing low-level support.  
3. Provide a final overall risk classification covering the entire 10-year timeline, aggregating the 6-month data.  
4. Provide rationale for risk classifications (deliverables 2 and 3), for example:  
   > "High Risk: Likely to need long-term care placement.  
   > Rationale: Rapid decline in ADL independence over last 3 months; no informal carer support identified."

### Sample Prompt  for Deliverable 1

Create a concise, narrative-style summary (150-220 words) of a client's journey, designed for UK social workers to quickly understand the client's situation from provided case notes and assessments. Base the summary solely on available data only do not assume or invent details. The summary should read like a compelling story, focusing on the "golden thread" of the client's life and care needs, avoiding analytical or overly detailed breakdowns. Include the following key elements, if available: age, current placement (e.g., home, care home), care arrangements (e.g., carer visits, 24-hour care), past medical and psychiatric history, family involvement, chronic issues, current risks (e.g., falls, self-neglect), clinical description, specific support needs (e.g., dressing, meals), and relevant legal or medical statuses (e.g., DOLS, DNACPR, allergies). Prioritize a human-centered, empathetic tone that highlights the client's circumstances and care context. Use person-centered, strengths-based language (e.g., "living with dementia" instead of "suffering from dementia"), avoiding stigma, and highlight the client's humanity, preferences, and any cultural or identity factors.
Follow this outline: a. Introduction: Start with basic demographics (e.g., age, gender if relevant) and current living situation. b. Journey: Summarise key life events, past medical/psychiatric history, family involvement, and chronic issues.  c. Current Context: Describe placement (e.g., home, care home), care arrangements (e.g., carer visits, 24-hour support), risks (e.g., falls, self-neglect), clinical needs, specific support requirements (e.g., assistance with dressing, meals), and legal/medical statuses (e.g., DoLS, DNACPR, allergies, safeguarding concerns). d. Outlook: End with strengths, preferences, and potential next steps if evident.
For example: "Ahmed, a resilient 78-year-old widower from a South Asian background, lives independently at home with daily support from his daughter and community carers. His journey includes managing diabetes and a history of depression following migration, but he draws strength from his faith and gardening hobby. Currently, he faces mobility risks from arthritis, requiring twice-daily visits for medication and meal prep, under a DoLS authorisation. He prefers culturally appropriate meals and values family involvement in decisions."



[RC - Inference Mechanism Prompts.md](https://github.com/user-attachments/files/23743018/RC.-.Inference.Mechanism.Prompts.md)


Note - please refer to Prince's folder on N8N to see his approach to get some ideas
