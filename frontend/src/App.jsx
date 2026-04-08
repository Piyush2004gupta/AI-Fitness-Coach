import React, { useState, useEffect, useRef } from 'react';
import { askQuestion, checkHealth } from './api';
import ReactMarkdown from 'react-markdown';
import { motion, AnimatePresence } from 'framer-motion';
import { ArrowUp, Copy, Check, Activity } from 'lucide-react';

function App() {
  const [query, setQuery] = useState('');
  const [messages, setMessages] = useState([]);
  const [isLoading, setIsLoading] = useState(false);
  const [copiedId, setCopiedId] = useState(null);
  const [isOnline, setIsOnline] = useState(false);
  
  const endOfMessagesRef = useRef(null);
  const inputRef = useRef(null);

  // Focus input on load
  useEffect(() => {
    inputRef.current?.focus();
    checkHealth()
      .then(() => setIsOnline(true))
      .catch(() => setIsOnline(false));
  }, []);

  // Auto-scroll logic
  useEffect(() => {
    if (endOfMessagesRef.current) {
      endOfMessagesRef.current.scrollIntoView({ behavior: 'smooth' });
    }
  }, [messages, isLoading]);

  const handleSend = async (e) => {
    e?.preventDefault();
    if (!query.trim() || isLoading) return;

    const userQuery = query.trim();
    setQuery('');
    
    // Add user message immediately
    const userMsgId = Date.now().toString();
    setMessages(prev => [...prev, { id: userMsgId, role: 'user', content: userQuery }]);
    setIsLoading(true);

    try {
      const data = await askQuestion(userQuery);
      const aiMsgId = (Date.now() + 1).toString();
      setMessages(prev => [...prev, { id: aiMsgId, role: 'ai', content: data.answer, meta: { elapsed: data.elapsed_ms, chunks: data.context_chunks?.length } }]);
    } catch (error) {
      console.error("API Error:", error);
      const apiErrorMsg = error.response?.data?.detail 
        || "I'm having trouble connecting to the neural network. Please verify the backend is running on `localhost:8000`.";
      setMessages(prev => [...prev, { 
        id: (Date.now() + 1).toString(),
        role: 'ai', 
        content: `⚠️ **API Error:** ${apiErrorMsg}` 
      }]);
    } finally {
      setIsLoading(false);
    }
  };

  const handleKeyDown = (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      handleSend();
    }
  };

  const copyToClipboard = (text, id) => {
    navigator.clipboard.writeText(text);
    setCopiedId(id);
    setTimeout(() => setCopiedId(null), 2000);
  };

  return (
    <div className="flex flex-col h-screen bg-background font-sans text-textPrimary selection:bg-white/20 overflow-hidden">
      
      {/* Minimal Header */}
      <header className="h-14 flex items-center justify-center shrink-0 z-10 bg-background/80 backdrop-blur-md border-b border-borderContent">
        <div className="flex items-center gap-2">
          <Activity className="w-4 h-4 text-white text-opacity-80" />
          <span className="font-semibold text-[14px] tracking-wide text-white/90">FitCoach AI</span>
          <div className="flex items-center gap-1.5 ml-2 bg-surfaceHover px-2 py-0.5 rounded-full border border-borderContent">
            <span className={`w-1.5 h-1.5 rounded-full ${isOnline ? 'bg-green-500 shadow-[0_0_8px_rgba(34,197,94,0.6)]' : 'bg-red-500 shadow-[0_0_8px_rgba(239,68,68,0.6)]'}`}></span>
            <span className="text-[10px] uppercase tracking-wider text-textSecondary font-medium">{isOnline ? 'Online' : 'Offline'}</span>
          </div>
        </div>
      </header>

      {/* Main Chat Area */}
      <main className="flex-1 overflow-y-auto w-full relative min-h-0 scroll-smooth">
        <div className="w-full max-w-[800px] mx-auto px-4 sm:px-6 flex flex-col py-8 pb-32">
          
          {/* Empty State / Initial Prompt */}
          {messages.length === 0 && (
            <motion.div 
              initial={{ opacity: 0, scale: 0.95 }}
              animate={{ opacity: 1, scale: 1 }}
              transition={{ duration: 0.5, ease: "easeOut" }}
              className="my-32 flex flex-col items-center justify-center text-center space-y-4"
            >
              <div className="w-12 h-12 rounded-2xl bg-surface border border-white/5 shadow-glow flex items-center justify-center">
                <Activity className="w-6 h-6 text-white/70" />
              </div>
              <h2 className="text-2xl sm:text-3xl font-medium tracking-tight text-white/90">
                How can I help you train today?
              </h2>
            </motion.div>
          )}

          <AnimatePresence initial={false}>
            {messages.map((msg) => (
              <motion.div
                key={msg.id}
                initial={{ opacity: 0, y: 15 }}
                animate={{ opacity: 1, y: 0 }}
                transition={{ duration: 0.3, ease: 'easeOut' }}
                className={`py-6 flex w-full ${msg.role === 'user' ? 'justify-end' : 'justify-start'}`}
              >
                {/* User Bubble */}
                {msg.role === 'user' ? (
                  <div className="max-w-[70%] bg-surface border border-borderContent px-5 py-3.5 rounded-2xl rounded-br-sm shadow-md text-[15px] sm:text-[16px] leading-[1.6]">
                    {msg.content}
                  </div>
                ) : (
                  /* AI Card Structure */
                  <div className="w-full flex gap-4 xs:gap-5">
                    <div className="w-8 h-8 rounded-full bg-surface border border-borderContent shrink-0 shadow-sm flex items-center justify-center overflow-hidden">
                       <Activity className="w-4 h-4 text-white/70" />
                    </div>
                    
                    <div className="flex-1 min-w-0 flex flex-col pt-0.5">
                      <div className="markdown-body">
                        <ReactMarkdown>{msg.content}</ReactMarkdown>
                      </div>
                      
                      {/* Interaction Actions */}
                      <div className="mt-3 flex items-center">
                        <button 
                          onClick={() => copyToClipboard(msg.content, msg.id)}
                          className="flex items-center gap-1.5 text-xs font-medium text-textSecondary hover:text-white transition-colors py-1 pl-0 pr-2"
                        >
                          {copiedId === msg.id ? (
                            <><Check className="w-3.5 h-3.5" /> Copied</>
                          ) : (
                            <><Copy className="w-3.5 h-3.5" /> Copy</>
                          )}
                        </button>
                        {msg.meta && (
                          <span className="text-[11px] text-textSecondary/60 ml-3 hidden sm:inline-block">
                            {msg.meta.chunks} sources · {msg.meta.elapsed}ms
                          </span>
                        )}
                      </div>
                    </div>
                  </div>
                )}
              </motion.div>
            ))}
          </AnimatePresence>

          {/* Typing Indicator */}
          {isLoading && (
            <motion.div 
              initial={{ opacity: 0, y: 10 }}
              animate={{ opacity: 1, y: 0 }}
              className="py-6 flex w-full gap-4 xs:gap-5"
            >
              <div className="w-8 h-8 rounded-full bg-surface border border-borderContent shrink-0 shadow-sm flex items-center justify-center">
                 <Activity className="w-4 h-4 text-white/70" />
              </div>
              <div className="flex items-center gap-1.5 h-8">
                <motion.div 
                  className="w-2 h-2 rounded-full bg-white/40"
                  animate={{ opacity: [0.4, 1, 0.4] }}
                  transition={{ duration: 1.4, repeat: Infinity, ease: "easeInOut", delay: 0 }}
                />
                <motion.div 
                  className="w-2 h-2 rounded-full bg-white/40"
                  animate={{ opacity: [0.4, 1, 0.4] }}
                  transition={{ duration: 1.4, repeat: Infinity, ease: "easeInOut", delay: 0.2 }}
                />
                <motion.div 
                  className="w-2 h-2 rounded-full bg-white/40"
                  animate={{ opacity: [0.4, 1, 0.4] }}
                  transition={{ duration: 1.4, repeat: Infinity, ease: "easeInOut", delay: 0.4 }}
                />
              </div>
            </motion.div>
          )}

          <div ref={endOfMessagesRef} className="h-4" />
        </div>
      </main>

      {/* Deep Input Section */}
      <div className="shrink-0 bg-background pt-2 pb-6 px-4 border-t border-borderContent/30 bg-gradient-to-t from-background via-background to-transparent">
        <div className="max-w-[800px] mx-auto relative">
          
          <form 
            onSubmit={handleSend}
            className="relative bg-inputBg border border-borderContent rounded-[24px] shadow-lg focus-glow flex items-end transition-all py-1 pl-4 pr-1 sm:pl-6 sm:pr-2"
          >
            <textarea
              ref={inputRef}
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              onKeyDown={handleKeyDown}
              placeholder="Ask your fitness coach anything..."
              className="w-full bg-transparent text-white border-0 focus:ring-0 resize-none py-3.5 mb-1 focus:outline-none placeholder-textSecondary text-[15px] sm:text-[16px] leading-snug custom-scrollbar min-h-[52px] max-h-48"
              rows={1}
            />
            
            <div className="shrink-0 p-1 mb-1 relative">
              <button
                type="submit"
                disabled={!query.trim() || isLoading}
                className="w-10 h-10 flex items-center justify-center rounded-full bg-white text-black disabled:bg-surfaceHover disabled:text-textSecondary transition-all duration-200 shadow-sm hover:opacity-90 active:scale-95 disabled:hover:opacity-100 disabled:active:scale-100 disabled:shadow-none"
              >
                {isLoading ? (
                  <motion.div 
                    animate={{ rotate: 360 }}
                    transition={{ duration: 2, repeat: Infinity, ease: "linear" }}
                    className="w-4 h-4 border-2 border-textSecondary border-t-transparent rounded-full"
                  />
                ) : (
                  <ArrowUp className="w-5 h-5" strokeWidth={2.5} />
                )}
              </button>
            </div>
          </form>

          <p className="text-center text-[11px] text-textSecondary mt-3 font-medium opacity-80">
            AI Coach may produce inaccurate information about workouts or health. Always verify safely.
          </p>
        </div>
      </div>
    
    </div>
  );
}

export default App;
