# winter_school_AI

[🌨️ Winter 🧣🧤🥶  school for AI](https://www.c2d3.cam.ac.uk/events/ai-problem-solving-winter-2027) teaching working professionals the basics of AI, Python programming, LLMs and agentic _stuff_

Prerequisities: working knowledge of Python or programming.

## Syllabus

[📝 Detailed Syllabus and Learning Outcomes](ai_winter_school_syllabus.md)

## Outline

- Wednesday 6th January 1:30 PM UK time


- Unsupervised ML 1 – Soumya Banerjee 1 hour 45 mins

[Intro to Python](https://cambiotraining.github.io/ml-unsupervised/materials/python_refresher.html)

[🎮 Activities, and Intro to Unsupervised Machine Learning and activities to play around in the browser](https://cambiotraining.github.io/ml-unsupervised/materials/walkthrough.html)

Difference between unsupervised and supervised machine learning

[Fundamental concept in machine learning/bias variance tradeoff](https://www.youtube.com/watch?v=4_la9-Ehvmo)

[Simpler models are better/bias variance](https://github.com/neelsoumya/basic_statistics/blob/master/bias_variance.png)

[An interactive animation to help understand how neural networks work](https://ncase.me/neurons)

[How does a neural network learn using backpropagation (animation)](https://teaching-neural-network-animation.streamlit.app/)

[Build your own machine learning model in the browser](https://teachablemachine.withgoogle.com)


- Unsupervised ML 2 – Soumya Banerjee 1 hour 30 mins

[Practical](https://cambiotraining.github.io/ml-unsupervised/)

How to [🎮 🛠️normalize data](https://cambiotraining.github.io/ml-unsupervised/materials/normalization.html)

How to visualize

Spot trends: Exercise spot what is wrong

Use Python to visualize and do [PCA using the `pca` package](https://cambiotraining.github.io/ml-unsupervised/materials/normalization.html) and [🎮 🛠️tSNE (optionally)](https://cambiotraining.github.io/ml-unsupervised/materials/tsne.html) and get `feel` of data

- Thursday 7th January 1:30 PM UK time


[🎮 🛠️ Practical](https://cambiotraining.github.io/ml-unsupervised/materials/tsne.html#exercise-hands-on-practical-applying-tsne-to-another-dataset)

[Segue to LLMs](https://neelsoumya.github.io/teaching_llm_applications/materials/week01_intro_and_history.html#part-2-the-deep-learning-revolution-15-mins)

[Why use `dimensionality reduction`](https://cambiotraining.github.io/ml-unsupervised/materials/walkthrough.html) using 📖 book example

- _Recall_ how neural networks work using [backpropagation](https://teaching-neural-network-animation.streamlit.app/)

- _Recall_ neural networks [animation](https://ncase.me/neurons/)

- _Recall_ sigmoid nodes and join them up together to make a network

- [Scanned notes intro LLM](materials/scanned_notes_intro_LLM.pdf)

- [Polished notes intro to LLM](materials/intro_LLM_notes_latex.pdf)

- 🤔 ❓ will _one-hot_ encoding work? 

- 🤔 all words will be equidistant from each other! _Aardvark_ is equidistant from _starship_ and _anemone_ 

- this will not capture concepts

- 🤔we need a representation that will capture meaning and _context_

- 🤔context captures meaning


- [🎥 Video (short) explaining how Aardvark and anemone get represented](https://youtube.com/shorts/yV2CqJ9hiww)


![image](images/embeddings_concept.png)


![image](images/embedding_3blue1brown.png)

- 🔑🔐tokens that have similar meanings should have similar values

![image](images/tokens_onehot_meaning.png)

- use one ☝️ token/word/representation/embedding to predict the next word (this is supervised learning and is done using a neural network and backpropagation)

- if you cannot predict the next word well enough, you change the representation/embedding and try again (backpropagation)

- train on internet scale data

_Concept_ 🧩 🚀💡🔑🔐  do this enough times and the representations will encode _meaning_ (because meaning/context helps you predict better)


_Concept_ 🧩 🚀 Link to the [Bitter Lesson by Sutton](https://www.cs.utexas.edu/~eunsol/courses/data/bitter_lesson.pdf)

>The _Bitter Lesson_ is that if you give it enough data, computers can solve this task


- The Bitter Lesson has profound implications for contemporary large language models (LLMs) and autonomous robotics. The remarkable capabilities of LLMs, emerging from large-scale pre-training on vast datasets and computational resources, suggest that sophisticated linguistic and reasoning behaviours may emerge without explicitly encoding the underlying structures of human cognition. 

- Similarly, in robotics, the increasing use of large-scale learning, simulation, reinforcement learning and embodied interaction raises the possibility that general-purpose learning mechanisms may eventually outperform manually engineered representations of physical environments and human-designed control strategies. 

- This leads to a more fundamental question about human intelligence. 

> If machines can acquire competencies that surpass human capabilities in increasingly diverse domains, does this suggest that the cognitive abilities we traditionally considered uniquely human are less exceptional than we assumed? 

> Perhaps human intelligence is not defined by an exclusive set of computational capabilities, but by the particular constraints, embodiment, social context and evolutionary history within which those capabilities developed. 


- [🎥 videos on what LLMs can do in robotics](https://neelsoumya.github.io/teaching_robots_navigation/LLM_robots.html#back-to-robotics)

> if everything can be learnt with huge amounts of data (navigation, science, driving), are humans not that special?

[Link and segue between unsupervised learning and PCAs (see diagram on last page)](https://github.com/neelsoumya/public_teaching_unsupervised_learning/blob/main/pca_notes_advanced_2.pdf) and [polished diagram here](https://github.com/neelsoumya/public_teaching_unsupervised_learning/blob/main/PCA_advanced_lecture_notes_polished.pdf) and [notes here](materials/unsupervised_learning_and_llm_embeddings.md) and [diagram here](materials/unsupervised_learning_to_llm_embeddings.pdf)

[🎥 Unsupervised learning is the first step towards LLMs: video by _3blue1brown_](https://www.youtube.com/watch?v=LPZh9BOjkQs)



[Intro to transformers](https://docs.science.ai.cam.ac.uk/large-language-models/)

[Another simpler intro to transformers](https://neelsoumya.github.io/teaching_llm_applications/materials/transformers.html)

Diagrams below

- [quick intro material](https://neelsoumya.github.io/teaching_llm_applications/materials/transformers.html)

![image](https://neelsoumya.github.io/teaching_llm_applications/images/head.png)

![image](https://neelsoumya.github.io/teaching_llm_applications/images/multiple_heads_recap.png)


[Diagram of transformers](https://neelsoumya.github.io/teaching_llm_applications/materials/transformers.html#intro-to-transformers-jay-alammar-course)

🤔❓ How to extend this to genes, materials science, robotics, video, audio? Everything is a _token_

- Key idea: 💡 everything is a token

- Key 💡🔑🔐 idea: you can _attend_ to this token (*attention* is all you need)

- activity on using LLM to find kitchen

[🎮 🛠️Practical on absolute basic transformers](https://github.com/neelsoumya/winter_school_AI/blob/main/practicals/absolute_basic_transformers.ipynb)

[🤔❓ How does ChatGPT serve 900 million users?](https://neelsoumya.github.io/teaching_llm_applications/materials/900m_users_chatGPT.html)


## 🎮 Hackathon

- Students in India expose to startup mentality
- Think about _problems_ and not _technologies_
- Think about creating _employment_ and not just becoming an _employee_ (`startup mentality`)
- Guest lectures on journey and problems to be expected in startups
- Saikat, Urgin, Madhuparna et al.
- Real world problems, synthetic data
- Work with people from other domains (MBA, Finance and CS) and create a solution
- Deploy using [huggingface spaces or `streamlit` or `gradio`](https://neelsoumya.github.io/visualization_lecture/exercises/exercise_week7.html#huggingface)
- Pitch in 5 minutes

- [Hackathon `README`](materials/HACKATHON_GUIDE.md)
- [Hackathon for retail and hospitality case study `README`](materials/PROBLEM_STATEMENT.md) 
- [Hackathon for AI for Math](materials/MATH_AI.md)
- [Hackathon voice model SuperStay](materials/SuperStay_Voice_POS_Hackathon_Brief.pdf)


## Agentic and LLM hackathon

- [Agentic and LLM hackathon by Radzim Sendyka](agentic.md)


## Software

**How to use in Colab:**

- Open a new notebook in [Google Colab](https://colab.research.google.com/)

- If you want to run the notebooks in Colab, you can also use the _Open in Colab_ badge below:

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com)


- Run the commands in code cells.

- You can now create notebooks and run any of the scripts in Google Colab.


## Contact

Soumya Banerjee
