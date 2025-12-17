import { useState, useEffect } from 'react';
import Sidebar from './components/Sidebar';
import Header from './components/Header';
import Dashboard from './components/Dashboard';
import ChatInput from './components/ChatInput';
import { checkHealth } from './services/api';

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

  return (
    <div className="bg-black text-white h-screen flex overflow-hidden selection:bg-white selection:text-black font-sans">
      <Sidebar />
      <main className="flex-1 flex flex-col relative bg-[#050505]">
        <Header
          showThoughts={showThoughts}
          setShowThoughts={setShowThoughts}
          isOnline={isOnline}
          lastModel={lastModel}
        />
        <Dashboard messages={messages} isLoading={isLoading} />
        <ChatInput
          onSendMessage={addMessage}
          isLoading={isLoading}
          setIsLoading={setIsLoading}
          showThoughts={showThoughts}
        />
      </main>
    </div>
  );
}

export default App;
