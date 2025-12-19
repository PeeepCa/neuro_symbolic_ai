import { useState, useEffect } from 'react';
import Sidebar from './components/Sidebar';
import Header from './components/Header';
import Dashboard from './components/Dashboard';
import ChatInput from './components/ChatInput';
import DatabasePanel from './components/DatabasePanel';
import SettingsPanel from './components/SettingsPanel';
import { ThemeProvider } from './contexts/ThemeContext';
import { checkHealth, sendMessage } from './services/api';

type View = 'chat' | 'database' | 'settings';

export interface Message {
  id: string;
  role: 'user' | 'assistant' | 'system';
  content: string;
  timestamp: Date;
  thought?: string;
  intent?: string;
}

export interface ModelInfo {
  name: string | null;
  size: number | null;
}

function App() {
  const [messages, setMessages] = useState<Message[]>([]);
  const [isLoading, setIsLoading] = useState(false);
  const [showThoughts, setShowThoughts] = useState(false);
  const [isOnline, setIsOnline] = useState(false);
  const [lastModel, setLastModel] = useState<ModelInfo>({ name: null, size: null });
  const [activeView, setActiveView] = useState<View>('chat');
  const [codeMode, setCodeMode] = useState(false);

  // Check API health on mount and periodically
  useEffect(() => {
    const checkStatus = async () => {
      const online = await checkHealth();
      setIsOnline(online);
    };

    checkStatus();
    const interval = setInterval(checkStatus, 30000); // Check every 30 seconds

    return () => clearInterval(interval);
  }, []);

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
    setMessages(prev => [...prev, newMessage]);

    // Track model from AI responses
    if (role === 'assistant' && modelInfo) {
      setLastModel({
        name: modelInfo.name || null,
        size: modelInfo.size || null
      });
    }
  };

  // Handler for example prompts from welcome screen
  const handleExamplePrompt = async (prompt: string) => {
    // If code mode is active, prepend instruction
    const finalPrompt = codeMode
      ? `[Code Mode] ${prompt}`
      : prompt;

    // Build history from existing messages (limited to last 5 for performance)
    const history = messages
      .filter(m => m.role === 'user' || m.role === 'assistant')
      .slice(-5)  // Keep only last 5 messages for fast inference
      .map(m => ({ role: m.role, content: m.content }));

    // Add user message
    addMessage('user', prompt);
    setIsLoading(true);

    try {
      const response = await sendMessage(finalPrompt, { showThoughts, history });
      // Ensure result is a string
      let aiContent: string;
      if (response.result === null || response.result === undefined) {
        aiContent = response.error || 'No response';
      } else if (typeof response.result === 'string') {
        aiContent = response.result;
      } else {
        aiContent = JSON.stringify(response.result, null, 2);
      }

      const thought = showThoughts && response.thought ? response.thought : undefined;
      if (thought) {
        aiContent = `💭 **Thinking:**\n${thought}\n\n**Response:**\n${aiContent}`;
      }
      addMessage('assistant', aiContent, undefined, {
        name: response.model_name,
        size: response.model_size
      });
    } catch (error) {
      console.error("Failed to send message", error);
      addMessage('assistant', 'Sorry, I encountered an error. Please try again.');
    } finally {
      setIsLoading(false);
    }
  };

  // Handler for starting a new chat
  const handleNewChat = () => {
    setMessages([]);
    setLastModel({ name: null, size: null });
    setActiveView('chat');
  };

  // Handler for view changes
  const handleViewChange = (view: View) => {
    setActiveView(view);
  };

  // Handler for code mode toggle
  const handleCodeModeToggle = () => {
    setCodeMode(prev => !prev);
    // Switch to chat view when toggling code mode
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
              isLoading={isLoading}
              setIsLoading={setIsLoading}
              showThoughts={showThoughts}
              codeMode={codeMode}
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
