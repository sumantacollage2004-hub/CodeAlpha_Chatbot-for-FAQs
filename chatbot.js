/**
 * chatbot.js — FAQ Chatbot Engine + UI Controller
 * Uses NLP engine from nlp.js (loaded first).
 */

/* ══════════════════════════════════════════
   FAQ DATABASE (Tech Product / General)
══════════════════════════════════════════ */
const FAQ_DATA = [
  // ── Account & Auth ──
  {
    category: '🔐 Account',
    question: 'How do I reset my password?',
    answer: 'To reset your password: go to the login page → click "Forgot Password" → enter your registered email → check your inbox for a reset link (valid for 24 hours). If you don\'t see it, check your spam folder.',
  },
  {
    category: '🔐 Account',
    question: 'How do I create a new account?',
    answer: 'Click "Sign Up" on the homepage, fill in your name, email, and password, then verify your email address. Your account will be active within minutes.',
  },
  {
    category: '🔐 Account',
    question: 'Can I change my email address?',
    answer: 'Yes! Go to Settings → Profile → Email, enter your new address, and confirm it via the verification link sent to your new email.',
  },
  {
    category: '🔐 Account',
    question: 'How do I enable two-factor authentication?',
    answer: 'Navigate to Settings → Security → Two-Factor Authentication. You can use an authenticator app (Google Authenticator, Authy) or SMS. We strongly recommend using an authenticator app for better security.',
  },
  {
    category: '🔐 Account',
    question: 'My account is locked. What should I do?',
    answer: 'Accounts lock after 5 failed login attempts. Wait 15 minutes for automatic unlock, or click "Forgot Password" to reset it immediately. Contact support if the issue persists.',
  },
  // ── Billing & Pricing ──
  {
    category: '💳 Billing',
    question: 'What payment methods do you accept?',
    answer: 'We accept Visa, MasterCard, American Express, PayPal, UPI, and net banking. For enterprise plans, we also support bank transfers and purchase orders.',
  },
  {
    category: '💳 Billing',
    question: 'How do I cancel my subscription?',
    answer: 'Go to Settings → Subscription → Cancel Plan. Your access continues until the end of your billing period. We don\'t offer partial refunds, but you\'ll retain access for the full paid period.',
  },
  {
    category: '💳 Billing',
    question: 'Do you offer a free trial?',
    answer: 'Yes! We offer a 14-day free trial with full access to all Pro features — no credit card required. After the trial, you can choose to subscribe or downgrade to the free plan.',
  },
  {
    category: '💳 Billing',
    question: 'How do I download my invoice or receipt?',
    answer: 'Go to Settings → Billing → Invoice History. All your invoices are listed there as downloadable PDFs, useful for tax or expense reporting.',
  },
  {
    category: '💳 Billing',
    question: 'Is there a student or educational discount?',
    answer: 'Yes! We offer a 50% discount for verified students and educators. Apply at our pricing page with your .edu email address or institutional ID.',
  },
  // ── Technical / Product ──
  {
    category: '⚙️ Technical',
    question: 'Which browsers are supported?',
    answer: 'We support the latest versions of Chrome, Firefox, Safari, and Edge. We recommend Chrome or Firefox for the best experience. Internet Explorer is not supported.',
  },
  {
    category: '⚙️ Technical',
    question: 'Is there a mobile app available?',
    answer: 'Yes! Our iOS app is available on the App Store and our Android app is on Google Play. Both apps sync seamlessly with your web account in real time.',
  },
  {
    category: '⚙️ Technical',
    question: 'How do I export my data?',
    answer: 'Go to Settings → Data → Export. You can export your data as CSV, JSON, or PDF. The export will be emailed to you within 10 minutes for large datasets.',
  },
  {
    category: '⚙️ Technical',
    question: 'Does the app work offline?',
    answer: 'Our mobile apps support offline mode for viewing and editing cached content. Changes sync automatically when you reconnect to the internet.',
  },
  {
    category: '⚙️ Technical',
    question: 'How do I integrate with third-party tools?',
    answer: 'We support integrations with Slack, Google Workspace, Microsoft 365, Zapier, and more. Go to Settings → Integrations to browse and connect available tools. We also offer a REST API for custom integrations.',
  },
  {
    category: '⚙️ Technical',
    question: 'What is the maximum file upload size?',
    answer: 'Free plan: 10MB per file. Pro plan: 250MB per file. Enterprise plan: 5GB per file. Supported formats include PDF, DOCX, XLSX, PNG, JPG, MP4, and ZIP.',
  },
  // ── Privacy & Security ──
  {
    category: '🛡️ Security',
    question: 'Is my data secure and private?',
    answer: 'Absolutely. All data is encrypted in transit (TLS 1.3) and at rest (AES-256). We are SOC 2 Type II certified and GDPR compliant. We never sell your data to third parties.',
  },
  {
    category: '🛡️ Security',
    question: 'How do I delete my account and data?',
    answer: 'Go to Settings → Account → Delete Account. This permanently deletes all your data within 30 days in accordance with GDPR. This action is irreversible, so please export your data first.',
  },
  {
    category: '🛡️ Security',
    question: 'Do you comply with GDPR?',
    answer: 'Yes. We are fully GDPR compliant. You have the right to access, correct, export, and delete your personal data at any time. Our Data Processing Agreement (DPA) is available on request.',
  },
  // ── Support ──
  {
    category: '📞 Support',
    question: 'How do I contact customer support?',
    answer: 'You can reach us via live chat (bottom-right bubble), email at support@nexusbot.io, or phone (Mon–Fri, 9AM–6PM IST). Pro and Enterprise customers get priority support with guaranteed response times.',
  },
  {
    category: '📞 Support',
    question: 'What are your support hours?',
    answer: 'Live chat and email support: Monday–Friday, 9 AM to 6 PM IST. For critical issues, Enterprise customers have 24/7 emergency support. Our help center is available 24/7 at docs.nexusbot.io.',
  },
  {
    category: '📞 Support',
    question: 'Is there documentation or a knowledge base?',
    answer: 'Yes! Visit docs.nexusbot.io for our full knowledge base, video tutorials, API reference, and getting-started guides. We update it weekly with new content.',
  },
];

/* ══════════════════════════════════════════
   NLP INDEX BUILD
══════════════════════════════════════════ */
const faqTokens = FAQ_DATA.map(f => NLP.preprocess(f.question + ' ' + f.answer));
const vocab     = NLP.buildVocabulary(faqTokens);
const idfMap    = NLP.buildIDF(faqTokens, vocab);
const faqVectors = faqTokens.map(toks => NLP.tfIdf(toks, vocab, idfMap));

/* ══════════════════════════════════════════
   MATCH ENGINE
══════════════════════════════════════════ */
const CONFIDENCE_THRESHOLD = 0.08;

function findBestMatch(userQuery) {
  const userToks = NLP.preprocess(userQuery);
  if (userToks.length === 0) return null;

  const userVec = NLP.tfIdf(userToks, vocab, idfMap);

  let bestScore = -1, bestIdx = -1;
  faqVectors.forEach((faqVec, i) => {
    const cosScore  = NLP.cosine(userVec, faqVec);
    const boost     = NLP.keywordBoost(userToks, faqTokens[i]);
    const score     = Math.min(1, cosScore + boost);
    if (score > bestScore) { bestScore = score; bestIdx = i; }
  });

  if (bestScore < CONFIDENCE_THRESHOLD) return null;
  return { faq: FAQ_DATA[bestIdx], score: bestScore, index: bestIdx };
}

/* ══════════════════════════════════════════
   UI CONTROLLER
══════════════════════════════════════════ */
const $ = id => document.getElementById(id);
const chatMessages    = $('chatMessages');
const userInput       = $('userInput');
const sendBtn         = $('sendBtn');
const clearBtn        = $('clearBtn');
const confidenceWrapper = $('confidenceWrapper');
const confidenceFill  = $('confidenceFill');
const confPct         = $('confPct');
const totalFaqsEl     = $('totalFaqs');
const queriesHandledEl= $('queriesHandled');
const accuracyEl      = $('accuracy');
const topicList       = $('topicList');

let queriesHandled = 0;
let totalConfidence = 0;

/* ── Stats ── */
totalFaqsEl.textContent = FAQ_DATA.length;

/* ── Populate Sidebar Topics ── */
const categories = [...new Set(FAQ_DATA.map(f => f.category))];
categories.forEach(cat => {
  const li = document.createElement('li');
  li.className = 'topic-item';
  li.innerHTML = `<span class="topic-icon">${cat.split(' ')[0]}</span>${cat.split(' ').slice(1).join(' ')}`;
  li.addEventListener('click', () => {
    const sample = FAQ_DATA.find(f => f.category === cat);
    if (sample) setInput(sample.question);
  });
  topicList.appendChild(li);
});

/* ── Welcome Message ── */
function renderWelcome() {
  chatMessages.innerHTML = '';
  const div = document.createElement('div');
  div.className = 'welcome-msg';
  div.innerHTML = `
    <span class="welcome-icon">⬡</span>
    <h2>Hello! I'm NexusBot</h2>
    <p>Ask me anything about accounts, billing, technical support, or privacy.<br/>
       I'll find the best answer from our FAQ database using NLP.</p>
    <div class="welcome-chips" id="welcomeChips"></div>
  `;
  chatMessages.appendChild(div);

  const chips = [
    'How do I reset my password?',
    'Do you have a free trial?',
    'Is my data secure?',
    'How to contact support?',
    'Is there a mobile app?',
  ];
  const chipsEl = document.getElementById('welcomeChips');
  chips.forEach(q => {
    const btn = document.createElement('button');
    btn.className = 'chip';
    btn.textContent = q;
    btn.addEventListener('click', () => { setInput(q); handleSend(); });
    chipsEl.appendChild(btn);
  });
}

/* ── Add Message ── */
function addMessage(role, content, score = null) {
  const div = document.createElement('div');
  div.className = `message ${role}`;

  const avatar = document.createElement('div');
  avatar.className = 'avatar';
  avatar.textContent = role === 'bot' ? '⬡' : '✦';

  const bubble = document.createElement('div');
  bubble.className = 'bubble';
  bubble.textContent = content;

  if (score !== null && role === 'bot') {
    const meta = document.createElement('div');
    meta.className = 'bubble-meta';

    const scoreClass = score >= 0.55 ? 'high' : score >= 0.3 ? 'mid' : 'low';
    const pct = Math.round(score * 100);
    meta.innerHTML = `
      <span class="match-score ${scoreClass}">${pct}% match</span>
      <span class="match-label">Cosine similarity · TF-IDF</span>
    `;
    bubble.appendChild(meta);
    updateConfidenceBar(score);
  }

  div.appendChild(avatar);
  div.appendChild(bubble);
  chatMessages.appendChild(div);
  chatMessages.scrollTop = chatMessages.scrollHeight;
}

/* ── Typing Indicator ── */
function showTyping() {
  const div = document.createElement('div');
  div.className = 'message bot typing-indicator';
  div.id = 'typingIndicator';
  div.innerHTML = `
    <div class="avatar">⬡</div>
    <div class="bubble"><div class="dots"><span></span><span></span><span></span></div></div>
  `;
  chatMessages.appendChild(div);
  chatMessages.scrollTop = chatMessages.scrollHeight;
}
function removeTyping() {
  const t = $('typingIndicator');
  if (t) t.remove();
}

/* ── Confidence Bar ── */
function updateConfidenceBar(score) {
  const pct = Math.round(score * 100);
  const color = score >= 0.55 ? '#00e5a0' : score >= 0.3 ? '#ffcc00' : '#ff4466';
  confidenceWrapper.style.display = 'flex';
  requestAnimationFrame(() => {
    confidenceFill.style.width  = `${pct}%`;
    confidenceFill.style.background = color;
    confPct.textContent = `${pct}%`;
    confPct.style.color = color;
  });
}

/* ── Handle Send ── */
function handleSend() {
  const query = userInput.value.trim();
  if (!query) return;

  // Clear welcome if present
  const welcome = chatMessages.querySelector('.welcome-msg');
  if (welcome) welcome.remove();

  // Show user message
  addMessage('user', query);
  userInput.value = '';
  autoResize();
  sendBtn.disabled = true;

  showTyping();

  // Simulate NLP processing delay
  setTimeout(() => {
    removeTyping();

    const result = findBestMatch(query);
    if (result) {
      addMessage('bot', result.faq.answer, result.score);
      queriesHandled++;
      totalConfidence += result.score;
      queriesHandledEl.textContent = queriesHandled;
      const avgPct = Math.round((totalConfidence / queriesHandled) * 100);
      accuracyEl.textContent = `${avgPct}%`;
    } else {
      addMessage('bot',
        "I couldn't find a strong match for your question in the FAQ database. " +
        "Try rephrasing, or ask about accounts, billing, technical issues, or privacy. " +
        "You can also contact our support team directly.",
        0.04
      );
      queriesHandled++;
      queriesHandledEl.textContent = queriesHandled;
    }
    sendBtn.disabled = false;
  }, 700 + Math.random() * 400);
}

/* ── Auto-resize textarea ── */
function autoResize() {
  userInput.style.height = 'auto';
  userInput.style.height = Math.min(userInput.scrollHeight, 120) + 'px';
}

/* ── Set input from outside ── */
function setInput(text) {
  userInput.value = text;
  autoResize();
  userInput.focus();
}

/* ── Event Listeners ── */
sendBtn.addEventListener('click', handleSend);
userInput.addEventListener('input', autoResize);
userInput.addEventListener('keydown', e => {
  if (e.key === 'Enter' && !e.shiftKey) {
    e.preventDefault();
    handleSend();
  }
});

clearBtn.addEventListener('click', () => {
  renderWelcome();
  confidenceWrapper.style.display = 'none';
});

/* ── Init ── */
renderWelcome();
