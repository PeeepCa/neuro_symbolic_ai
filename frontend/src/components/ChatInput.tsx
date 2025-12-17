// import { sendMessage } from '../services/api'; 
// We will uncomment above after next step or auto-add it. 
// Actually I should add import.

import { useState } from 'react';
import { sendMessage } from '../services/api';

const ChatInput = () => {
    const [input, setInput] = useState('');
    const [loading, setLoading] = useState(false);

    const handleKeyDown = async (e: React.KeyboardEvent) => {
        if (e.key === 'Enter' && input.trim() && !loading) {
            setLoading(true);
            try {
                console.log("Sending:", input);
                const response = await sendMessage(input);
                console.log("Response:", response);
                // TODO: Update chat history via context or props (out of scope for now, just logging)
            } catch (error) {
                console.error("Failed to send message", error);
            } finally {
                setLoading(false);
                setInput('');
            }
        }
    }

    return (
        <div className="p-8 bg-gradient-to-t from-black via-black to-transparent">
            <div className="max-w-3xl mx-auto relative group">
                <input
                    type="text"
                    placeholder="Ask Symboliq..."
                    className="w-full bg-[#0A0A0A] border border-neutral-800 text-white rounded-xl py-4 px-6 pr-12 focus:outline-none focus:border-white focus:ring-1 focus:ring-white/20 transition-all font-light placeholder:text-neutral-600 shadow-2xl"
                    value={input}
                    onChange={(e) => setInput(e.target.value)}
                    onKeyDown={handleKeyDown}
                />
                <div className="absolute right-4 top-1/2 transform -translate-y-1/2 text-neutral-600 flex items-center gap-2">
                    <span className="text-xs border border-neutral-800 px-1.5 py-0.5 rounded font-mono">⏎</span>
                </div>
            </div>
            <div className="text-center mt-4">
                <p className="text-[10px] text-neutral-700 font-mono tracking-widest uppercase">
                    Running Locally • No Data Leaves This Device
                </p>
            </div>
        </div>
    );
};

export default ChatInput;
