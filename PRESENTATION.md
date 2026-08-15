# Presentation Script: Recognition of Children's Handwriting

**Team:** Guy Ratzin (208831636) and Sean Simoni (208918359)

This is a spoken script for presenting the project. Each section is what to say,
in order. Suggested total time: 10 to 15 minutes. Lines in *(parentheses italic)*
are stage directions, not text to read aloud.

---

## 1. Opening (about 1 minute)

"Hello. We are Guy Ratzin and Sean Simoni, and our project is an Optical Character
Recognition system, or OCR, built specifically for the handwriting of
elementary-school children.

The goal is simple to state: you give the system a photograph of a handwritten
English word or sentence, and it gives you back the text in digital form. What makes
it interesting is *whose* handwriting we are reading. Children's writing is far messier
than adult writing, and that is exactly the problem we set out to solve."

---

## 2. Why this problem is hard (about 1.5 minutes)

"Regular OCR is built for printed text or tidy adult handwriting. Children's writing
breaks almost every assumption those systems rely on:

- Letter sizes are inconsistent, even within a single word.
- Baselines wander; the writing drifts up and down instead of sitting on the line.
- Spacing is irregular, so it is unclear where one word ends and the next begins.
- Letters are often malformed or reversed, like a 'b' that looks like a 'd', or an
  'a' shaped like a 'q'.

Because of all this, an off-the-shelf model trained on adult handwriting makes a lot
of mistakes on a child's page. Our job was to close that gap."

---

## 3. The approach: a hybrid pipeline (about 2 minutes)

*(Show the pipeline diagram.)*

"Our solution is a hybrid pipeline. It has two halves that do very different jobs.

The first half is **classical computer vision**, using OpenCV. Its job is to clean up
and prepare the photo, and to cut the page into individual lines of text.

The second half is a **deep-learning model**, which does the actual reading, turning a
picture of a line into a string of characters.

Concretely, a photo flows through three stages:

**Stage one, preprocessing.** We convert the image to grayscale, remove noise, correct
the tilt of the page so the text is level, and enhance the contrast so faint pencil
strokes become clear. This turns an unpredictable phone photo into a clean, standardized
image.

**Stage two, line segmentation.** Our recognizer reads one line at a time, so we split
the page into single-line crops. We do this by highlighting the ink, merging the letters
of each line into a single blob, drawing a box around each blob, and sorting the boxes
from top to bottom. We even handle the case where a letter from one line touches the line
below it, by splitting them apart at the gap between them.

**Stage three, recognition.** Each line crop is fed to the deep-learning model, which
outputs the text.

The two halves are kept separate on purpose, so we can improve the reader without touching
the preprocessing, and the other way around."

---

## 4. The model, and how we trained it (about 2.5 minutes)

"For the reading model we used **TrOCR**. TrOCR is a transformer model with two parts: a
vision transformer that looks at the image, and a text transformer that writes out the
characters, one at a time, using the image as context.

We started from a version of TrOCR that Microsoft pretrained on a large amount of *adult*
English handwriting. This is our **base model**. Out of the box it reads neat writing well,
but, as we expected, it stumbles on children's malformed letters.

To fix this, we **fine-tuned** it. Fine-tuning means we continued training the model on our
own data, so it adapts to the new style without forgetting what it already knew.

Here is how we did it responsibly:

- We collected real children's handwriting, cropped it into individual lines, and
  transcribed each line by hand to create ground-truth labels.
- We split the data by source picture, into training, validation, and test sets. This is
  important: it means no single page appears in both training and testing, so our scores
  are honest and not inflated by memorization.
- Because we only had a small amount of data, we used augmentation. On every training pass
  we slightly rotate, shear, warp, and re-light the images. This multiplies the effective
  size of the dataset without changing what the words say.
- We used a low learning rate, so the model adapts gently instead of overwriting its
  pretrained knowledge, and we kept the version that scored best on the validation set.

The result is our **fine-tuned model**: it keeps the base model's skill on clean writing,
and it reads a much larger share of messy child letters correctly."

---

## 5. Results (about 3 minutes)

*(Show the results tables from the report.)*

"We compared the base model and our fine-tuned model on two sets of images: a set of clean
rendered samples, and a set of real photographs of children's single-line sentences. Every
image went through the full pipeline. We count a line as correctly recognized when the words
are read correctly, treating a stray trailing period as a formatting difference, not a real
error.

On the rendered samples, our fine-tuned model was perfect on all of them. The base model was
almost as good; its only slip was adding a period after a name.

On the real children's handwriting, the difference was clear. Across all eleven images, our
fine-tuned model correctly recognized **nine**, and the base model only **six**.

But the count is not the whole story. What matters is *which* images. Our model won every
genuinely hard line. For example:

- The sentence 'The cat slept on the soft pillow.' The base model produced garbage:
  'The cat slept, zero, quote, the soft filled.' Our fine-tuned model read it perfectly.
- The sentence 'Please close the window before you leave.' The base model read the last word
  as 'have'. Our model got 'leave' correct.

The two models also fail in different ways. The base model has a habit of adding stray
punctuation. Our fine-tuned model instead sometimes drops the final period, or, on the very
hardest line, drops the last word. These are narrower, more predictable mistakes than the
base model's outright misreadings.

There is exactly one line where the base model had a small edge, the hardest sentence in the
set, where neither model was fully correct. Everywhere else, including the clean samples, our
fine-tuned model wins.

Our honest conclusion: fine-tuning worked. The model is meaningfully better on the exact kind
of writing this project is about, and its remaining errors point clearly at what more data
would fix."

---

## 6. Live demo (about 2 minutes)

*(Optional. Run the web UI.)*

"Let me show it working. We launch a small local web application.

*(Run: `python scripts/app.py`, open the browser link.)*

I'll drag in a photo of a child's sentence. On the right you can see the individual lines the
system detected, and next to each one, the text it read. You can also switch between the base
model and our fine-tuned model from this dropdown, to see the difference live.

Everything runs offline on this laptop; nothing is sent to the internet."

---

## 7. What we learned, and next steps (about 1 minute)

"A few takeaways from the project:

- The biggest lever on accuracy was **data quality and quantity**, not clever settings. When
  we once added a low-resolution page, it actually made the model worse, and our evaluation
  caught it, so we rejected that version.
- Keeping the classical vision and the deep-learning parts separate made the system easy to
  debug and improve.
- The clearest path to a better model from here is simply more labeled pages, from more
  children, in the target style.

Thank you. We are happy to take questions."

---

## 8. Anticipated questions (preparation notes, not read aloud)

**Q: Why TrOCR and not train a model from scratch?**
Training a strong handwriting recognizer from scratch needs a very large dataset and a lot of
compute. Starting from a model already trained on adult handwriting lets us reach good results
by adapting it with a small amount of children's data.

**Q: What are CER and WER?**
Character Error Rate and Word Error Rate. They measure how many characters or words the model
got wrong, divided by the number in the ground truth. Lower is better; zero is perfect.

**Q: How much data did you train on?**
A small set of hand-labeled real lines. This is deliberately a small-data setting, which is why
augmentation and careful validation mattered so much.

**Q: Does it need a GPU?**
No. It runs on a normal laptop. On Apple Silicon it uses the built-in GPU automatically, and
otherwise it falls back to the CPU.

**Q: Is it online?**
No. After a one-time download of the base model, everything runs offline.
