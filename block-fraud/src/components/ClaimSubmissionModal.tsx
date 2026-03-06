import { useState } from "react";
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { toast } from "sonner";
import { FileText, Shield, User, Car, AlertTriangle, Upload, DollarSign, Plus, Target, CheckCircle, XCircle, Zap } from "lucide-react";

interface ClaimSubmissionModalProps {
  open: boolean;
  onClose: () => void;
  onSuccess: () => void;
}

const CATEGORIES = {
  Make: ["Honda", "Toyota", "Ford", "Mazda", "Chevrolet", "Pontiac", "Accura", "Dodge", "Mercury", "Nisson", "VW", "Saab", "Saturn", "Jaguar", "Lexus", "Mercedes", "BMW", "Porsche"],
  VehiclePrice: ["less than 20000", "20000 to 29000", "30000 to 39000", "40000 to 59000", "60000 to 69000", "more than 69000"],
  PolicyType: ["Sport - Liability", "Sport - Collision", "Sport - All Perils", "Sedan - Liability", "Sedan - Collision", "Sedan - All Perils", "Utility - Liability", "Utility - Collision", "Utility - All Perils"],
  Age: ["16 to 17", "18 to 20", "21 to 25", "26 to 30", "31 to 35", "36 to 40", "41 to 50", "51 to 65", "over 65"],
  DriverRating: ["1", "2", "3", "4"],
  AgeOfVehicle: ["new", "2 years", "3 years", "4 years", "5 years", "6 years", "7 years", "more than 7"],
  AccidentArea: ["Urban", "Rural"],
  Fault: ["Policy Holder", "Third Party"],
  PoliceReportFiled: ["Yes", "No"],
  WitnessPresent: ["Yes", "No"],
  VehicleCategory: ["Sport", "Sedan", "Utility"],
  AgentType: ["External", "Internal"],
  BasePolicy: ["Liability", "Collision", "All Perils"],
};

const ClaimSubmissionModal = ({ open, onClose, onSuccess }: ClaimSubmissionModalProps) => {
  const [loading, setLoading] = useState(false);
  const [saving, setSaving] = useState(false);
  const [predictionResult, setPredictionResult] = useState<any>(null);
  const [claimImage, setClaimImage] = useState<File | null>(null);
  const [imagePreview, setImagePreview] = useState<string | null>(null);
  const [formData, setFormData] = useState({
    Deductible: "500",
    
    VehiclePrice: "",
    PolicyType: "",
    Age: "",
    DriverRating: "",
    PastNumberOfClaims: "0",
    Make: "",
    AgeOfVehicle: "",
    Days_Policy_Accident: "30",
    AccidentArea: "",
    Fault: "",
    PoliceReportFiled: "No",
    WitnessPresent: "No",
    // Hidden/Default fields for the ML model
    Month: "Jan",
    WeekOfMonth: "1",
    DayOfWeek: "Monday",
    DayOfWeekClaimed: "Monday",
    MonthClaimed: "Jan",
    WeekOfMonthClaimed: "1",
    Sex: "Male",
    MaritalStatus: "Single",
    VehicleCategory: "Sedan",
    PolicyNumber: "0",
    RepNumber: "1",
    Days_Policy_Claim: "more than 30",
    AgeOfPolicyHolder: "26 to 30",
    AgentType: "External",
    NumberOfSuppliments: "none",
    AddressChange_Claim: "no change",
    NumberOfCars: "1 vehicle",
    Year: "2024",
    BasePolicy: "Collision",
  });

  const handleImageChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) {
      setClaimImage(file);
      const reader = new FileReader();
      reader.onload = (event) => {
        setImagePreview(event.target?.result as string);
      };
      reader.readAsDataURL(file);
    }
  };

  const handleClear = () => {
    setFormData({
      ...formData,
      Deductible: "500",
      VehiclePrice: "",
      PolicyType: "",
      Age: "",
      DriverRating: "",
      PastNumberOfClaims: "0",
      Make: "",
      AgeOfVehicle: "",
      Days_Policy_Accident: "30",
      AccidentArea: "",
      Fault: "",
      PoliceReportFiled: "No",
      WitnessPresent: "No",
    });
    setClaimImage(null);
    setImagePreview(null);
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setLoading(true);

    try {
      const token = localStorage.getItem("jwt");
      if (!token) throw new Error("Not authenticated");

      // Construct request body
      const payload = {
        ...formData,
        Deductible: parseInt(formData.Deductible),
        DriverRating: parseInt(formData.DriverRating),
        PastNumberOfClaims: parseInt(formData.PastNumberOfClaims),
        Days_Policy_Accident: parseInt(formData.Days_Policy_Accident),
        WeekOfMonth: parseInt(formData.WeekOfMonth),
        WeekOfMonthClaimed: parseInt(formData.WeekOfMonthClaimed),
        Year: parseInt(formData.Year),
      };

      // Use FormData for multimodal (text + image)
      const submitData = new FormData();
      submitData.append("claim_data", JSON.stringify(payload));
      if (claimImage) {
        submitData.append("image", claimImage);
      }

      const res = await fetch("http://localhost:8000/api/predict", {
        method: "POST",
        headers: {
          "Authorization": `Bearer ${token}`
        },
        body: submitData,
      });

      if (!res.ok) {
        const err = await res.json().catch(() => null);
        throw new Error(err?.detail || "Fraud analysis failed");
      }

      const result = await res.json();
      setPredictionResult(result);
      toast.success(`Analysis Complete: ${result.risk_level} Risk detected`);
    } catch (error: any) {
      toast.error(error.message || "Failed to analyze claim");
    } finally {
      setLoading(false);
    }
  };

  const handleSaveClaim = async () => {
    if (!predictionResult) return;
    setSaving(true);

    try {
      const token = localStorage.getItem("jwt");
      const res = await fetch("http://localhost:8000/api/save", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "Authorization": `Bearer ${token}`
        },
        body: JSON.stringify(predictionResult),
      });

      if (!res.ok) throw new Error("Failed to save claim");

      toast.success("Claim submitted successfully!");
      setPredictionResult(null);
      onSuccess();
      onClose();
    } catch (error: any) {
      toast.error(error.message || "Error saving claim");
    } finally {
      setSaving(false);
    }
  };

  return (
    <Dialog open={open} onOpenChange={onClose}>
      <DialogContent className={`${predictionResult ? 'max-w-5xl' : 'max-w-2xl'} max-h-[95vh] overflow-y-auto bg-white border-primary/20 p-0 shadow-2xl transition-all duration-500`}>
        <div className={`grid grid-cols-1 ${predictionResult ? 'md:grid-cols-2' : ''}`}>
          {/* FORM SECTION */}
          <div className={`p-6 ${predictionResult ? 'border-r border-gray-100' : ''}`}>
            <DialogTitle className="flex items-center gap-3 text-2xl font-bold mb-2">
              <span role="img" aria-label="clipboard">📋</span> Claim & Evidence
            </DialogTitle>
            <DialogDescription className="text-muted-foreground mb-6">
              Please provide all necessary details and evidence for your insurance claim. Our multimodal AI will analyze the submission for fraud indicators.
            </DialogDescription>

            <form onSubmit={handleSubmit} className="space-y-8">
              {/* FINANCIAL DETAILS */}
              <div className="space-y-4">
                <div className="flex items-center gap-2 text-xs font-bold text-blue-600 uppercase tracking-widest">
                  <DollarSign className="w-4 h-4" /> FINANCIAL DETAILS
                </div>

                <div className="space-y-2">
                  <Label htmlFor="Deductible">Deductible Amount *</Label>
                  <Input
                    id="Deductible"
                    type="number"
                    placeholder="e.g., 500"
                    value={formData.Deductible}
                    onChange={(e) => setFormData({ ...formData, Deductible: e.target.value })}
                    required
                    className="h-12 border-gray-200 focus:border-blue-400 focus:ring-blue-400"
                    disabled={!!predictionResult}
                  />
                </div>

                <div className="space-y-2">
                  <Label htmlFor="VehiclePrice">Vehicle Price *</Label>
                  <Select
                    value={formData.VehiclePrice}
                    onValueChange={(value) => setFormData({ ...formData, VehiclePrice: value })}
                    required
                    disabled={!!predictionResult}
                  >
                    <SelectTrigger className="h-12 border-gray-200">
                      <SelectValue placeholder="" />
                    </SelectTrigger>
                    <SelectContent>
                      {CATEGORIES.VehiclePrice.map(val => (
                        <SelectItem key={val} value={val}>{val}</SelectItem>
                      ))}
                    </SelectContent>
                  </Select>
                </div>

                <div className="space-y-2">
                  <Label htmlFor="PolicyType">Policy Type *</Label>
                  <Select
                    value={formData.PolicyType}
                    onValueChange={(value) => setFormData({ ...formData, PolicyType: value })}
                    required
                    disabled={!!predictionResult}
                  >
                    <SelectTrigger className="h-12 border-gray-200">
                      <SelectValue placeholder="" />
                    </SelectTrigger>
                    <SelectContent>
                      {CATEGORIES.PolicyType.map(val => (
                        <SelectItem key={val} value={val}>{val}</SelectItem>
                      ))}
                    </SelectContent>
                  </Select>
                </div>
              </div>

              {/* CLAIMANT PROFILE */}
              <div className="space-y-4 pt-4 border-t border-gray-100">
                <div className="flex items-center gap-2 text-xs font-bold text-blue-600 uppercase tracking-widest">
                  <User className="w-4 h-4" /> CLAIMANT PROFILE
                </div>

                <div className="space-y-2">
                  <Label htmlFor="Age">Age Group *</Label>
                  <Select
                    value={formData.Age}
                    onValueChange={(value) => setFormData({ ...formData, Age: value })}
                    required
                    disabled={!!predictionResult}
                  >
                    <SelectTrigger className="h-12 border-gray-200">
                      <SelectValue placeholder="" />
                    </SelectTrigger>
                    <SelectContent>
                      {CATEGORIES.Age.map(val => (
                        <SelectItem key={val} value={val}>{val}</SelectItem>
                      ))}
                    </SelectContent>
                  </Select>
                </div>

                <div className="space-y-2">
                  <Label htmlFor="DriverRating">Driver Rating *</Label>
                  <Select
                    value={formData.DriverRating}
                    onValueChange={(value) => setFormData({ ...formData, DriverRating: value })}
                    required
                    disabled={!!predictionResult}
                  >
                    <SelectTrigger className="h-12 border-gray-200">
                      <SelectValue placeholder="" />
                    </SelectTrigger>
                    <SelectContent>
                      {CATEGORIES.DriverRating.map(val => (
                        <SelectItem key={val} value={val}>{val}</SelectItem>
                      ))}
                    </SelectContent>
                  </Select>
                </div>

                <div className="space-y-2">
                  <Label htmlFor="PastNumberOfClaims">Past Claims *</Label>
                  <Input
                    id="PastNumberOfClaims"
                    type="number"
                    placeholder="e.g., 2"
                    value={formData.PastNumberOfClaims}
                    onChange={(e) => setFormData({ ...formData, PastNumberOfClaims: e.target.value })}
                    required
                    className="h-12 border-gray-200"
                    disabled={!!predictionResult}
                  />
                </div>
              </div>

              {/* VEHICLE DETAILS */}
              <div className="space-y-4 pt-4 border-t border-gray-100">
                <div className="flex items-center gap-2 text-xs font-bold text-blue-600 uppercase tracking-widest">
                  <Car className="w-4 h-4" /> VEHICLE DETAILS
                </div>

                <div className="space-y-2">
                  <Label htmlFor="Make">Vehicle Make *</Label>
                  <Select
                    value={formData.Make}
                    onValueChange={(value) => setFormData({ ...formData, Make: value })}
                    required
                    disabled={!!predictionResult}
                  >
                    <SelectTrigger className="h-12 border-gray-200">
                      <SelectValue placeholder="" />
                    </SelectTrigger>
                    <SelectContent>
                      {CATEGORIES.Make.map(val => (
                        <SelectItem key={val} value={val}>{val}</SelectItem>
                      ))}
                    </SelectContent>
                  </Select>
                </div>

                <div className="space-y-2">
                  <Label htmlFor="AgeOfVehicle">Age of Vehicle *</Label>
                  <Select
                    value={formData.AgeOfVehicle}
                    onValueChange={(value) => setFormData({ ...formData, AgeOfVehicle: value })}
                    required
                    disabled={!!predictionResult}
                  >
                    <SelectTrigger className="h-12 border-gray-200">
                      <SelectValue placeholder="" />
                    </SelectTrigger>
                    <SelectContent>
                      {CATEGORIES.AgeOfVehicle.map(val => (
                        <SelectItem key={val} value={val}>{val}</SelectItem>
                      ))}
                    </SelectContent>
                  </Select>
                </div>
              </div>

              {/* CLAIM DETAILS */}
              <div className="space-y-4 pt-4 border-t border-gray-100">
                <div className="flex items-center gap-2 text-xs font-bold text-blue-600 uppercase tracking-widest">
                  <AlertTriangle className="w-4 h-4" /> CLAIM DETAILS
                </div>

                <div className="space-y-2">
                  <Label htmlFor="Days_Policy_Accident">Days Until Accident *</Label>
                  <Input
                    id="Days_Policy_Accident"
                    type="number"
                    placeholder="e.g., 30"
                    value={formData.Days_Policy_Accident}
                    onChange={(e) => setFormData({ ...formData, Days_Policy_Accident: e.target.value })}
                    required
                    className="h-12 border-gray-200"
                    disabled={!!predictionResult}
                  />
                </div>

                <div className="space-y-2">
                  <Label htmlFor="AccidentArea">Accident Area *</Label>
                  <Select
                    value={formData.AccidentArea}
                    onValueChange={(value) => setFormData({ ...formData, AccidentArea: value })}
                    required
                    disabled={!!predictionResult}
                  >
                    <SelectTrigger className="h-12 border-gray-200">
                      <SelectValue placeholder="" />
                    </SelectTrigger>
                    <SelectContent>
                      {CATEGORIES.AccidentArea.map(val => (
                        <SelectItem key={val} value={val}>{val}</SelectItem>
                      ))}
                    </SelectContent>
                  </Select>
                </div>

                <div className="space-y-2">
                  <Label htmlFor="Fault">Fault Type *</Label>
                  <Select
                    value={formData.Fault}
                    onValueChange={(value) => setFormData({ ...formData, Fault: value })}
                    required
                    disabled={!!predictionResult}
                  >
                    <SelectTrigger className="h-12 border-gray-200">
                      <SelectValue placeholder="" />
                    </SelectTrigger>
                    <SelectContent>
                      {CATEGORIES.Fault.map(val => (
                        <SelectItem key={val} value={val}>{val}</SelectItem>
                      ))}
                    </SelectContent>
                  </Select>
                </div>
              </div>

              {/* EVIDENCE & DOCUMENTATION */}
              <div className="space-y-4 pt-4 border-t border-gray-100">
                <div className="flex items-center gap-2 text-xs font-bold text-blue-600 uppercase tracking-widest">
                  <FileText className="w-4 h-4" /> EVIDENCE & DOCUMENTATION
                </div>

                <div className="space-y-2">
                  <Label htmlFor="PoliceReportFiled">Police Report Filed *</Label>
                  <Select
                    value={formData.PoliceReportFiled}
                    onValueChange={(value) => setFormData({ ...formData, PoliceReportFiled: value })}
                    required
                    disabled={!!predictionResult}
                  >
                    <SelectTrigger className="h-12 border-gray-200">
                      <SelectValue placeholder="" />
                    </SelectTrigger>
                    <SelectContent>
                      {CATEGORIES.PoliceReportFiled.map(val => (
                        <SelectItem key={val} value={val}>{val}</SelectItem>
                      ))}
                    </SelectContent>
                  </Select>
                </div>

                <div className="space-y-2">
                  <Label htmlFor="WitnessPresent">Witness Present *</Label>
                  <Select
                    value={formData.WitnessPresent}
                    onValueChange={(value) => setFormData({ ...formData, WitnessPresent: value })}
                    required
                    disabled={!!predictionResult}
                  >
                    <SelectTrigger className="h-12 border-gray-200">
                      <SelectValue placeholder="" />
                    </SelectTrigger>
                    <SelectContent>
                      {CATEGORIES.WitnessPresent.map(val => (
                        <SelectItem key={val} value={val}>{val}</SelectItem>
                      ))}
                    </SelectContent>
                  </Select>
                </div>
              </div>

              {/* UPLOAD SECTION */}
              {!predictionResult && (
                <div className="space-y-4 pt-4 border-t border-gray-100">
                  <div className="flex items-center gap-2 text-xs font-bold text-blue-600 uppercase tracking-widest">
                    <Upload className="w-4 h-4" /> UPLOAD VEHICLE/DAMAGE IMAGE
                  </div>

                  <div className="space-y-2">
                    <Label htmlFor="claimImage">Claim Image (JPG/PNG)</Label>
                    <div className="flex flex-col gap-2">
                      <Input
                        id="claimImage"
                        type="file"
                        accept="image/*"
                        onChange={handleImageChange}
                        className="cursor-pointer file:bg-gray-100 file:border-0 file:rounded-md file:mr-4 hover:file:bg-gray-200"
                      />
                      <p className="text-[10px] text-gray-500">Upload vehicle/damage photo for CNN analysis</p>
                    </div>
                    {imagePreview && (
                      <div className="mt-4 flex justify-center border rounded-lg p-2 bg-gray-50">
                        <img src={imagePreview} alt="Preview" className="max-h-48 rounded-md shadow-sm" />
                      </div>
                    )}
                  </div>
                </div>
              )}

              {/* ACTION BUTTONS */}
              {!predictionResult && (
                <div className="flex gap-4 pt-4">
                  <Button
                    type="submit"
                    disabled={loading}
                    className="flex-1 h-14 bg-indigo-600 hover:bg-indigo-700 text-white font-bold rounded-xl shadow-lg transition-all"
                  >
                    {loading ? "Processing..." : (
                      <span className="flex items-center justify-center gap-2">
                        <span role="img" aria-label="search">🔍</span> Analyze Claim
                      </span>
                    )}
                  </Button>
                  <Button
                    type="button"
                    variant="secondary"
                    onClick={handleClear}
                    className="flex-1 h-14 bg-gray-100 hover:bg-gray-200 text-gray-700 font-bold rounded-xl"
                  >
                    Clear
                  </Button>
                </div>
              )}
            </form>
          </div>

          {/* RESULTS SECTION */}
          {predictionResult && (
            <div className="p-8 bg-slate-50 border-l border-gray-100 animate-in fade-in slide-in-from-right duration-500 overflow-y-auto">
              <div className="flex items-center justify-between mb-8">
                <h3 className="text-2xl font-bold flex items-center gap-2">
                  <Target className="w-6 h-6 text-indigo-600" /> Hybrid Analysis Results
                </h3>
                <Button
                  variant="ghost"
                  size="sm"
                  onClick={() => { setPredictionResult(null); onClose(); }}
                  className="rounded-full h-8 w-8 p-0"
                >
                  ✕
                </Button>
              </div>

              {imagePreview && (
                <div className="mb-8">
                  <Label className="text-[10px] font-bold text-gray-400 uppercase tracking-widest mb-2 block">
                    Uploaded Evidence
                  </Label>
                  <div className="rounded-2xl border-4 border-white shadow-xl overflow-hidden aspect-video relative group">
                    <img src={imagePreview} alt="Damage evidence" className="w-full h-full object-cover" />
                    <div className="absolute top-2 right-2 bg-black/50 backdrop-blur-md px-2 py-1 rounded-md text-[10px] text-white">
                      CNN Scan Active
                    </div>
                  </div>
                </div>
              )}

              <div className="grid grid-cols-2 gap-4 mb-8">
                <div className="bg-white p-4 rounded-2xl shadow-sm border border-gray-100">
                  <div className="text-[10px] font-bold text-gray-400 uppercase mb-1">Tabular Model</div>
                  <div className="text-[9px] text-gray-400 mb-2">(XGBoost - Claim Data)</div>
                  <div className="text-2xl font-bold text-indigo-600">
                    {(predictionResult.tabular_score * 100).toFixed(2)}%
                  </div>
                </div>
                <div className="bg-white p-4 rounded-2xl shadow-sm border border-gray-100">
                  <div className="text-[10px] font-bold text-gray-400 uppercase mb-1">Image Model</div>
                  <div className="text-[9px] text-gray-400 mb-2">(CNN - Vehicle/Damage)</div>
                  <div className="text-2xl font-bold text-indigo-600">
                    {(predictionResult.image_score * 100).toFixed(2)}%
                  </div>
                </div>
              </div>

              <div className="text-center mb-6">
                <div className="inline-block px-4 py-1 rounded-full bg-white shadow-sm border border-gray-100 text-xs font-bold mb-4">
                  {predictionResult.risk_level} Risk
                </div>

                <div className="relative pt-1">
                  <div className="bg-gradient-to-r from-indigo-500 to-purple-600 p-8 rounded-3xl shadow-2xl text-white">
                    <div className="text-[10px] font-bold uppercase tracking-[0.2em] mb-2 opacity-80">
                      <Zap className="w-3 h-3 inline mr-1" /> Hybrid Score
                    </div>
                    <div className="text-5xl font-black mb-2">
                      {(predictionResult.hybrid_score * 100).toFixed(2)}%
                    </div>
                    <div className="text-[10px] font-medium opacity-70">
                      Combined (Tabular + Vision Analysis)
                    </div>
                  </div>

                  {predictionResult.prediction === 1 ? (
                    <div className="absolute -top-3 -right-3 bg-red-500 text-white p-2 rounded-full shadow-lg border-2 border-white">
                      <XCircle className="w-6 h-6" />
                    </div>
                  ) : (
                    <div className="absolute -top-3 -right-3 bg-emerald-500 text-white p-2 rounded-full shadow-lg border-2 border-white">
                      <CheckCircle className="w-6 h-6" />
                    </div>
                  )}
                </div>
              </div>

              <div className="space-y-3">
                <div className="bg-amber-50 border border-amber-200 p-4 rounded-xl flex gap-3 items-start">
                  <div className="p-1 bg-amber-200 rounded-md text-amber-700">
                    <CheckCircle className="w-4 h-4" />
                  </div>
                  <p className="text-[11px] text-amber-800 leading-relaxed">
                    Image analysis completed using ResNet18 CNN. Visual indicators verify damage consistency.
                  </p>
                </div>

                <div className="bg-indigo-50 border border-indigo-200 p-4 rounded-xl flex gap-3 items-start">
                  <div className="p-1 bg-indigo-200 rounded-md text-indigo-700">
                    <FileText className="w-4 h-4" />
                  </div>
                  <p className="text-[11px] text-indigo-800 leading-relaxed font-medium">
                    {predictionResult.risk_level === "High"
                      ? "HIGH RISK - Requires detailed investigation and manual image verification."
                      : "LOW RISK - Claim appears consistent with historical valid patterns."}
                  </p>
                </div>
              </div>

              <Button
                className="w-full mt-8 h-12 rounded-xl bg-slate-900 hover:bg-slate-800 text-white font-bold"
                onClick={handleSaveClaim}
                disabled={saving}
              >
                {saving ? "Saving..." : "Finalize & Submit Claim"}
              </Button>
              <Button
                variant="ghost"
                className="w-full mt-2 text-gray-500 text-xs"
                onClick={() => setPredictionResult(null)}
              >
                Go Back & Edit
              </Button>
            </div>
          )}
        </div>
      </DialogContent>
    </Dialog>
  );
};

export default ClaimSubmissionModal;
