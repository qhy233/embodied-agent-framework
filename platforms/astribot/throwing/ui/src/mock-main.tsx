import React from 'react';
import ReactDOM from 'react-dom/client';
import './mock.css';
import MyApp from './App';

ReactDOM.createRoot(document.getElementById('root')!).render(
  <React.StrictMode>
    <MyApp
      appId={import.meta.env.VITE_APP_ID ?? 'mock-app'}
      onExit={() => console.log('onExit called')}
    />
  </React.StrictMode>
);
