/**
 * nlp.js — NLP Engine
 * Implements: tokenization, stopword removal, stemming (Porter-lite),
 * TF-IDF weighting, and cosine similarity for FAQ matching.
 */

const NLP = (() => {

  /* ─── STOP WORDS ─── */
  const STOP_WORDS = new Set([
    'a','an','the','is','it','in','on','at','to','for','of','and','or','but',
    'not','be','been','are','was','were','this','that','there','their','they',
    'them','i','me','my','we','our','you','your','he','she','his','her','its',
    'do','does','did','have','has','had','will','would','can','could','should',
    'shall','may','might','must','from','with','about','by','as','up','if',
    'so','than','then','out','what','which','who','whom','when','where','how',
    'all','any','some','no','yes','please','tell','know','need','want','use',
    'get','go','give','make','take','see','come','just','like','more','very',
    'also','well','into','through','between','other','each','much','many','say',
  ]);

  /* ─── PORTER STEMMER (light) ─── */
  function stem(word) {
    if (word.length < 4) return word;
    const suffixes = [
      ['ational','ate'],['tional','tion'],['enci','ence'],['anci','ance'],
      ['izer','ize'],['ising','ise'],['izing','ize'],['essing','ess'],
      ['ational','al'],['fulness','ful'],['ousness','ous'],['iveness','ive'],
      ['ational','ate'],['alism','al'],['aliti','al'],['biliti','ble'],
      ['logi','log'],['ness',''],['ment',''],['ness',''],
      ['sses','ss'],['ies','i'],['ing',''],['ed',''],
      ['ings',''],['edly',''],['edly',''],['ness',''],['ments',''],
      ['ational','ate'],['tional','tion'],['ences','ence'],['ances','ance'],
    ];
    let w = word.toLowerCase();
    // Step 1: plurals / past tense
    if (w.endsWith('sses'))       w = w.slice(0,-2);
    else if (w.endsWith('ies'))   w = w.slice(0,-2);
    else if (!w.endsWith('ss') && w.endsWith('s')) w = w.slice(0,-1);
    if (w.endsWith('eed')) { if (w.length > 4) w = w.slice(0,-1); }
    else if ((w.endsWith('ed') || w.endsWith('ing')) && /[aeiou]/.test(w.slice(0,-2))) {
      w = w.endsWith('ing') ? w.slice(0,-3) : w.slice(0,-2);
      if (w.endsWith('at') || w.endsWith('bl') || w.endsWith('iz')) w += 'e';
      else if (/([^aeiou])\1$/.test(w) && !/[lsz]$/.test(w)) w = w.slice(0,-1);
    }
    // Step 2: common suffixes
    if (w.endsWith('ational'))    w = w.slice(0,-7) + 'ate';
    else if (w.endsWith('tional'))w = w.slice(0,-6) + 'tion';
    else if (w.endsWith('ness'))  w = w.slice(0,-4);
    else if (w.endsWith('ment'))  w = w.slice(0,-4);
    else if (w.endsWith('ful'))   w = w.slice(0,-3);
    else if (w.endsWith('ous'))   w = w.slice(0,-3);
    else if (w.endsWith('ize'))   w = w.slice(0,-3);
    else if (w.endsWith('ise'))   w = w.slice(0,-3);
    else if (w.endsWith('er') && w.length > 5) w = w.slice(0,-2);
    else if (w.endsWith('ly') && w.length > 5) w = w.slice(0,-2);
    return w;
  }

  /* ─── TOKENIZE ─── */
  function tokenize(text) {
    return text
      .toLowerCase()
      .replace(/[^a-z0-9\s]/g, ' ')
      .split(/\s+/)
      .filter(t => t.length > 1 && !STOP_WORDS.has(t));
  }

  /* ─── STEM TOKENS ─── */
  function preprocess(text) {
    return tokenize(text).map(stem);
  }

  /* ─── BUILD VOCABULARY from corpus ─── */
  function buildVocabulary(docs) {
    const vocab = new Set();
    docs.forEach(d => d.forEach(t => vocab.add(t)));
    return Array.from(vocab);
  }

  /* ─── TF-IDF VECTOR ─── */
  function tfIdf(tokens, vocab, idfMap) {
    const tf = {};
    tokens.forEach(t => { tf[t] = (tf[t] || 0) + 1; });
    const total = tokens.length || 1;
    return vocab.map(term => ((tf[term] || 0) / total) * (idfMap[term] || 0));
  }

  /* ─── IDF MAP ─── */
  function buildIDF(docs, vocab) {
    const N = docs.length;
    const idf = {};
    vocab.forEach(term => {
      const df = docs.filter(d => d.includes(term)).length;
      idf[term] = df > 0 ? Math.log((N + 1) / (df + 1)) + 1 : 0;
    });
    return idf;
  }

  /* ─── COSINE SIMILARITY ─── */
  function cosine(vecA, vecB) {
    let dot = 0, normA = 0, normB = 0;
    for (let i = 0; i < vecA.length; i++) {
      dot   += vecA[i] * vecB[i];
      normA += vecA[i] ** 2;
      normB += vecB[i] ** 2;
    }
    const denom = Math.sqrt(normA) * Math.sqrt(normB);
    return denom === 0 ? 0 : dot / denom;
  }

  /* ─── KEYWORD BOOST: exact / substring match bonus ─── */
  function keywordBoost(userTokens, faqTokens) {
    const userSet = new Set(userTokens);
    const overlap = faqTokens.filter(t => userSet.has(t)).length;
    const union   = new Set([...userTokens, ...faqTokens]).size;
    return union === 0 ? 0 : overlap / union * 0.25;  // max 0.25 bonus
  }

  /* ─── PUBLIC API ─── */
  return { preprocess, buildVocabulary, buildIDF, tfIdf, cosine, keywordBoost };

})();
