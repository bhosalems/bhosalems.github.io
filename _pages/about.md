---
layout: about
title: about
permalink: /
subtitle: "<span class='subtitle1'> <a class='university-link' href='https://www.buffalo.edu' target='_blank'>Computer Science PhD student,<br> University at Buffalo, The State University of New York</a></span>"

profile:
  align: left
  image: prof_pic.jpg
  image_circular: false # crops the image to make it circular
  more_info: >
    <p>301B Davis Hall</p>
    <p>UB North Campus</p>
    <p>Amherst, NY, 14260.</p>

news: true # includes a list of news items
selected_papers: true # includes a list of papers marked as "selected={true}"
social: true # includes social icons at the bottom of the page
---

I am a Computer Science PhD candidate co-advised by <a href='https://scholar.google.com/citations?hl=en&user=RoGOW9AAAAAJ&view_op=list_works&sortby=pubdate' target='_blank'>Dr. David Doermann</a> and <a href='https://cse.buffalo.edu/~jsyuan/' target='_blank'>Dr. Junsong Yuan</a>. Prior to this, I completed my Masters in CS, also at UB, and B.Tech at Walchand College of Engineering, Shivaji University, India. I developed deep-learning models for filesystems at Veritas Technologies LLC, where I was fortunate to be advised by <a href='https://scholar.google.com/citations?hl=en&user=WzjDCkAAAAAJ&view_op=list_works&sortby=pubdate' target='_blank'>Anindya Banerjee</a>.

My research interests are the **reliability and efficiency of multimodal generative models: diffusion models and multimodal LLMs**.

**Current research projects:**

- **Accelerated diffusion sampling**: making diffusion models generate in one or a few steps without losing quality (e.g., <a href='https://bhosalems.github.io/FisherDistill/' target='_blank'>FisherDistill</a>).
- **Multi-video understanding with memory models**: answering queries and grounding generated text across many videos.

<div class="cv-section">
  <div class="cv-column">
    <h3>Education</h3>
    <ul class="styled-list">
      <li><strong>PhD in Computer Science</strong> - University at Buffalo, The State University of New York (2023 - Expected 2027)</li>
      <li><strong>MS by Research in Computer Science</strong> - University at Buffalo, The State University of New York (2021 - 2023)</li>
      <li><strong>B.Tech in Information Technology</strong> - Walchand College of Engineering, Shivaji University, India (2013 - 2017)</li>
    </ul>

    <h3>Professional Experience</h3>
    <ul class="styled-list experience-list">
      <li>
        <div class="exp-entry">
          <div class="exp-logo-wrap">
            <img src="/assets/img/logos/amazon.svg" alt="Amazon">
          </div>
          <div>
            <strong>Applied Scientist Intern</strong> - Amazon, Seattle, WA (August 2026 - November 2026)
            <p>Research Topics: Efficient diffusion model sampling.</p>
          </div>
        </div>
      </li>
      <li>
        <div class="exp-entry">
          <div class="exp-logo-wrap">
            <img src="/assets/img/logos/jhu.png" alt="Johns Hopkins University">
          </div>
          <div>
            <strong>Visiting Research Scholar</strong> - Johns Hopkins University (June 2026 - August 2026)
            <p>Research Topics: Multi-video understanding.</p>
          </div>
        </div>
      </li>
      <li>
        <div class="exp-entry">
          <div class="exp-logo-wrap">
            <img src="/assets/img/logos/ub.png" alt="University at Buffalo">
          </div>
          <div>
            <strong>Research Assistant &amp; Lab Manager</strong> - Institute of Artificial Intelligence and Data Science, University at Buffalo (May 2022 - Present)
            <p>Research Topics: Multi-modal generative AI.</p>
          </div>
        </div>
      </li>
      <li>
        <div class="exp-entry">
          <div class="exp-logo-wrap">
            <img src="/assets/img/logos/veritas.png" alt="Veritas Technologies">
          </div>
          <div>
            <strong>Software Engineer and Intern</strong> - Veritas Technologies LLC, Pune, India (January 2017 - August 2021)
            <p>File-system efficiency: developed an LSTM-based resource scheduling algorithm that reduced task execution time by 56%.</p>
          </div>
        </div>
      </li>
    </ul>

  </div>
</div>

<style>
.cv-section {
  display: flex;
  flex-wrap: wrap;
  margin-top: 190px;
}
.cv-column {
  flex: 1;
  min-width: 300px;
  padding: 10px;
}
.cv-column ul.styled-list {
  list-style-type: disc;
  list-style-position: outside;
  margin-left: 20px;
}
.cv-column li {
  margin-bottom: 10px;
}
.cv-column strong {
  font-weight: bold;
}
.experience-list {
  list-style-type: none !important;
  margin-left: 0 !important;
}
.exp-entry {
  display: flex;
  align-items: center;
  gap: 16px;
  margin-bottom: 4px;
}
.exp-logo-wrap {
  width: 80px;
  height: 80px;
  flex-shrink: 0;
  display: flex;
  align-items: center;
  justify-content: center;
  background-color: #ffffff;
  border-radius: 8px;
  padding: 6px;
  box-sizing: border-box;
  border: 1px solid rgba(0, 0, 0, 0.08);
}
.exp-logo-wrap img {
  max-width: 100%;
  max-height: 100%;
  width: auto;
  height: auto;
  object-fit: contain;
}
</style>
