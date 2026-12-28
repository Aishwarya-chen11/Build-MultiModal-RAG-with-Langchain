# The chatbot that looks at the pictures

Most document chatbots only read the words, but the answer is often in a chart. This one puts text and images on the same map using CLIP, so one search covers both. GPT-4.1 then reads the paragraphs and looks at the pictures to answer.

[**Open the notebook**](multimodalopenai.ipynb)

## What it does

```mermaid
flowchart LR
    PDF --> T[Text chunks] --> C[CLIP]
    PDF --> I[Images] --> C
    C --> F[(FAISS)]
    Q[Your question] --> C2[CLIP] --> S[Nearest text and images]
    F --> S --> G[GPT-4.1] --> A[Answer]
```

1. **Read the PDF:** PyMuPDF pulls out the text and the images.
2. **Put both on one map:** CLIP turns each text chunk and each image into 512 numbers. Things with similar meanings land close together.
3. **Search:** the question goes on the same map, and FAISS finds its nearest neighbours.
4. **Answer:** the paragraphs and pictures it found go to GPT-4.1, along with the question.

## Try it on the sample

The sample is a one-page report with a few sentences and a bar chart.

![The sample page](Multimodal_sample.png)

The notebook asks three questions:

- What does the chart on page 1 show about revenue trends?
- Summarize the main findings from the document.
- What visual elements are present in the document?

The answers use both the text and the chart. They're saved in the notebook, so you can read them without a key.

## What to keep in mind

- **The sample is tiny.** It has one text chunk and one image, so every question finds both. It shows that the pipeline works, not that the search is good. Testing that needs longer documents and a list of questions with known answers.
- **CLIP reads only about 77 tokens at a time.** Chunks are up to 500 characters, so the end of a long one can be cut off in the search.
- **CLIP often rates text closer to text than to images.** In a longer report, charts may need a boost or their own search.
- **Nothing checks the answers yet.** My newer project, [Fine Print](https://github.com/Aishwarya-chen11/fine-print), is all about that.

## Run it

```bash
pip install -r requirements.txt
jupyter notebook multimodalopenai.ipynb
```

You need an OpenAI key, and each question is a paid API call. Put the key in a file called `.env`, and never commit that file:

```
OPENAI_API_KEY=your-key
```

To use your own PDF, change `pdf_path` in the notebook.

`multimodal_sample.pdf` is a recreation of the original sample page, with the same text and a matching chart.
