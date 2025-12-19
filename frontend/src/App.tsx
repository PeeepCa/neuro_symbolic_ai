import { useState, useEffect, useRef } from 'react';
import Sidebar from './components/Sidebar';
import Header from './components/Header';
import Dashboard from './components/Dashboard';
import ChatInput from './components/ChatInput';
import DatabasePanel from './components/DatabasePanel';
import SettingsPanel from './components/SettingsPanel';
import { ThemeProvider } from './contexts/ThemeContext';
import { checkHealth, sendMessageStream } from './services/api';

type View = 'chat' | 'database' | 'settings';

export interface Message {
  id: string;
  role: 'user' | 'assistant' | 'system';
  content: string;
  timestamp: Date;
  thought?: string;
  intent?: string;
}

export interface ChatSession {
  id: string;
  title: string;
  messages: Message[];
  createdAt: Date;
  updatedAt: Date;
}

export interface ModelInfo {
  name: string | null;
  size: number | null;
}

const CHAT_STORAGE_KEY = 'symboliq_chat_history';
const MAX_STORED_CHATS = 10;

// Helper to serialize/deserialize dates
const serializeSession = (session: ChatSession) => ({
  ...session,
  createdAt: session.createdAt.toISOString(),
  updatedAt: session.updatedAt.toISOString(),
  messages: session.messages.map(m => ({
    ...m,
    timestamp: m.timestamp.toISOString()
  }))
});

const deserializeSession = (data: any): ChatSession => ({
  ...data,
  createdAt: new Date(data.createdAt),
  updatedAt: new Date(data.updatedAt),
  messages: data.messages.map((m: any) => ({
    ...m,
    timestamp: new Date(m.timestamp)
  }))
});

function App() {
  const [chatSessions, setChatSessions] = useState<ChatSession[]>([]);
  const [currentSessionId, setCurrentSessionId] = useState<string | null>(null);
  const currentSessionIdRef = useRef<string | null>(null);  // Ref to avoid async issues
  const [messages, setMessages] = useState<Message[]>([]);
  const [isLoading, setIsLoading] = useState(false);
  const [showThoughts, setShowThoughts] = useState(false);
  const [isOnline, setIsOnline] = useState(false);
  const [lastModel, setLastModel] = useState<ModelInfo>({ name: null, size: null });
  const [activeView, setActiveView] = useState<View>('chat');
  const [codeMode, setCodeMode] = useState(false);

  // Keep ref in sync with state
  useEffect(() => {
    currentSessionIdRef.current = currentSessionId;
  }, [currentSessionId]);

  // Load chat sessions from localStorage on mount
  useEffect(() => {
    try {
      const stored = localStorage.getItem(CHAT_STORAGE_KEY);
      if (stored) {
        const parsed = JSON.parse(stored);
        const sessions = parsed.map(deserializeSession);
        setChatSessions(sessions);
      }
    } catch (e) {
      console.error('Failed to load chat history:', e);
    }
  }, []);

  // Save chat sessions to localStorage when they change
  useEffect(() => {
    if (chatSessions.length > 0) {
      try {
        const toStore = chatSessions.slice(0, MAX_STORED_CHATS).map(serializeSession);
        localStorage.setItem(CHAT_STORAGE_KEY, JSON.stringify(toStore));
      } catch (e) {
        console.error('Failed to save chat history:', e);
      }
    }
  }, [chatSessions]);

  // Check API health on mount and periodically
  useEffect(() => {
    const checkStatus = async () => {
      const online = await checkHealth();
      setIsOnline(online);
    };

    checkStatus();
    const interval = setInterval(checkStatus, 30000);

    return () => clearInterval(interval);
  }, []);

  // Generate title from first user message
  const generateTitle = (msgs: Message[]): string => {
    const firstUserMsg = msgs.find(m => m.role === 'user');
    if (firstUserMsg) {
      const title = firstUserMsg.content.slice(0, 40);
      return title.length < firstUserMsg.content.length ? title + '...' : title;
    }
    return 'New Chat';
  };

  // Save current session (uses ref to get current session ID)
  const saveCurrentSession = (newMessages: Message[]) => {
    if (newMessages.length === 0) return;

    const now = new Date();
    const sessionId = currentSessionIdRef.current;

    if (sessionId) {
      // Update existing session
      setChatSessions(prev => prev.map(s =>
        s.id === sessionId
          ? { ...s, messages: newMessages, title: generateTitle(newMessages), updatedAt: now }
          : s
      ));
    } else {
      // Create new session
      const newSessionId = Date.now().toString();
      const newSession: ChatSession = {
        id: newSessionId,
        title: generateTitle(newMessages),
        messages: newMessages,
        createdAt: now,
        updatedAt: now
      };
      // Update both ref and state
      currentSessionIdRef.current = newSessionId;
      setCurrentSessionId(newSessionId);
      setChatSessions(prev => [newSession, ...prev].slice(0, MAX_STORED_CHATS));
    }
  };

  const addMessage = (
    role: 'user' | 'assistant' | 'system',
    content: string,
    thought?: string,
    modelInfo?: { name?: string; size?: number }
  ) => {
    const newMessage: Message = {
      id: Date.now().toString(),
      role,
      content,
      timestamp: new Date(),
      thought,
    };

    setMessages(prev => {
      const updated = [...prev, newMessage];
      // Save to session after adding message
      setTimeout(() => saveCurrentSession(updated), 0);
      return updated;
    });

    // Track model from AI responses
    if (role === 'assistant' && modelInfo) {
      setLastModel({
        name: modelInfo.name || null,
        size: modelInfo.size || null
      });
    }
  };

  // Update the last message content (for streaming)
  const updateLastMessage = (content: string) => {
    setMessages(prev => {
      if (prev.length === 0) return prev;
      const updated = [...prev];
      updated[updated.length - 1] = {
        ...updated[updated.length - 1],
        content
      };
      // Save to session after update
      setTimeout(() => saveCurrentSession(updated), 0);
      return updated;
    });
  };

  // Handler for example prompts from welcome screen
  const handleExamplePrompt = async (prompt: string) => {
    const finalPrompt = codeMode ? `[Code Mode] ${prompt}` : prompt;

    const history = messages
      .filter(m => m.role === 'user' || m.role === 'assistant')
      .slice(-5)
      .map(m => ({ role: m.role, content: m.content }));

    addMessage('user', prompt);
    setIsLoading(true);
    let messageStarted = false;

    try {
      await sendMessageStream(
        finalPrompt,
        { showThoughts, history },
        {
          onToken: (accumulatedContent) => {
            if (!messageStarted) {
              addMessage('assistant', accumulatedContent);
              messageStarted = true;
            } else {
              updateLastMessage(accumulatedContent);
            }
          },
          onInfo: (model: string, modelSize: number | null) => {
            console.log(`Model info received: ${model}, size: ${modelSize}`);
            setLastModel({ name: model, size: modelSize });
          },
          onDone: (model: string, modelSize: number | null) => {
            console.log(`Streaming complete, model: ${model}, size: ${modelSize}`);
            setLastModel({ name: model, size: modelSize });
          },
          onError: (error) => {
            console.error("Streaming error:", error);
            if (!messageStarted) {
              addMessage('assistant', 'Sorry, I encountered an error. Please try again.');
            }
          }
        }
      );
    } catch (error) {
      console.error("Failed to send message", error);
      if (!messageStarted) {
        addMessage('assistant', 'Sorry, I encountered an error. Please try again.');
      }
    } finally {
      setIsLoading(false);
    }
  };

  // Handler for starting a new chat
  const handleNewChat = () => {
    setMessages([]);
    currentSessionIdRef.current = null;  // Reset ref
    setCurrentSessionId(null);
    setLastModel({ name: null, size: null });
    setActiveView('chat');
  };

  // Handler for loading a saved chat
  const handleLoadChat = (sessionId: string) => {
    const session = chatSessions.find(s => s.id === sessionId);
    if (session) {
      setMessages(session.messages);
      currentSessionIdRef.current = session.id;  // Update ref
      setCurrentSessionId(session.id);
      setActiveView('chat');
    }
  };

  // Handler for view changes
  const handleViewChange = (view: View) => {
    setActiveView(view);
  };

  // Handler for code mode toggle
  const handleCodeModeToggle = () => {
    setCodeMode(prev => !prev);
    if (activeView !== 'chat') {
      setActiveView('chat');
    }
  };

  // Render main content based on active view
  const renderMainContent = () => {
    switch (activeView) {
      case 'database':
        return <DatabasePanel />;
      case 'settings':
        return <SettingsPanel />;
      case 'chat':
      default:
        return (
          <>
            <Dashboard messages={messages} isLoading={isLoading} onSendMessage={handleExamplePrompt} />
            <ChatInput
              onSendMessage={addMessage}
              onUpdateMessage={updateLastMessage}
              onModelDetected={(model, size) => setLastModel({ name: model, size })}
              isLoading={isLoading}
              setIsLoading={setIsLoading}
              showThoughts={showThoughts}
              messages={messages}
            />
          </>
        );
    }
  };

  return (
    <ThemeProvider>
      <div
        className="h-screen flex overflow-hidden selection:bg-blue-500 selection:text-white font-sans"
        style={{ backgroundColor: 'var(--bg-primary)', color: 'var(--text-primary)' }}
      >
        <Sidebar
          onNewChat={handleNewChat}
          onLoadChat={handleLoadChat}
          chatSessions={chatSessions}
          currentSessionId={currentSessionId}
          activeView={activeView}
          onViewChange={handleViewChange}
          codeMode={codeMode}
          onCodeModeToggle={handleCodeModeToggle}
        />
        <main
          className="flex-1 flex flex-col relative"
          style={{ backgroundColor: 'var(--bg-secondary)' }}
        >
          <Header
            showThoughts={showThoughts}
            setShowThoughts={setShowThoughts}
            isOnline={isOnline}
            lastModel={lastModel}
            codeMode={codeMode}
          />
          {renderMainContent()}
        </main>
      </div>
    </ThemeProvider>
  );
}

export default App;
