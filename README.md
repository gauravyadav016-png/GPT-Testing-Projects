# LLM answer checker

A Streamlit app that checks whether an LLM's answers mean the same as the correct answers. Gemini judges each pair, and the result is added as a `correction_flag` column (1 = same meaning, 0 = not).

## Input

A CSV or Excel file with these columns:

| questions | correct_answers | answers_by_llm |
| --- | --- | --- |

## Run it

```bash
git clone https://github.com/gauravyadav016-png/GPT-Testing-Projects.git
cd GPT-Testing-Projects
pip install streamlit pandas openpyxl python-dotenv google-generativeai
```

1. Create a `.env` file containing `GOOGLE_API_KEY=your-key`, and do not commit it.
2. In `app.py`, replace `gemini-1.5-flash` with a current model name, because [Google has shut that model down](https://ai.google.dev/gemini-api/docs/deprecations).
3. Run `streamlit run app.py`, upload the file and click **Submit**.

## Limits

- A row whose API call fails is also flagged `0`, so check for error messages before reading the flags.
- The judge's verdicts have not been measured against human labels.
