import React from 'react';

interface ClaimAnalysisResultProps {
  tabularScore: number;
  imageScore: number;
  hybridScore: number;
  riskLevel: string;
  message: string;
}

const ClaimAnalysisResult: React.FC<ClaimAnalysisResultProps> = ({
  tabularScore,
  imageScore,
  hybridScore,
  riskLevel,
  message,
}) => {
  return (
    <div className="p-6 bg-white rounded-lg shadow-md">
      <div className="grid grid-cols-2 gap-4">
        <div className="p-4 border rounded-lg text-center">
          <h3 className="text-lg font-semibold">📊 Tabular Model</h3>
          <p className="text-2xl font-bold text-blue-600">{tabularScore}%</p>
          <p className="text-sm text-gray-500">(XGBoost - Claim Data)</p>
        </div>
        <div className="p-4 border rounded-lg text-center">
          <h3 className="text-lg font-semibold">🖼️ Image Model</h3>
          <p className="text-2xl font-bold text-purple-600">{imageScore}%</p>
          <p className="text-sm text-gray-500">(CNN - Vehicle/Damage)</p>
        </div>
      </div>
      <div className="mt-6 p-4 bg-purple-100 rounded-lg text-center">
        <h2 className="text-xl font-bold text-purple-700">High Risk</h2>
        <p className="text-3xl font-extrabold text-purple-900">{hybridScore}%</p>
        <p className="text-sm text-gray-500">Combined (40% Tabular + 60% Image)</p>
      </div>
      <div className="mt-4 text-center">
        <p className="text-sm text-yellow-600">✔ Image analysis completed using TensorFlow CNN</p>
        <p className="mt-2 text-red-600 font-semibold">📄 {message}</p>
      </div>
    </div>
  );
};

export default ClaimAnalysisResult;