import pandas as pd
import numpy as np
from file_operations import file_methods
from data_preprocessing import preprocessing
from data_ingestion import data_loader_prediction
from application_logging import logger
from Prediction_Raw_Data_Validation.predictionDataValidation import Prediction_Data_validation


class prediction:

    def __init__(self,path):
        self.file_object = open("Prediction_Logs/Prediction_Log.txt", 'a+')
        self.log_writer = logger.App_Logger()
        self.pred_data_val = Prediction_Data_validation(path)

    def predictionFromModel(self):

        try:
            self.pred_data_val.deletePredictionFile() #deletes the existing prediction file from last run!
            self.log_writer.log(self.file_object,'Start of Prediction')
            data_getter=data_loader_prediction.Data_Getter_Pred(self.file_object,self.log_writer)
            data=data_getter.get_data()

            preprocessor = preprocessing.Preprocessor(self.file_object, self.log_writer)
            data = preprocessor.remove_columns(data,
                                               ['policy_number', 'policy_bind_date', 'policy_state', 'insured_zip',
                                                'incident_location', 'incident_date', 'incident_state', 'incident_city',
                                                'insured_hobbies', 'auto_make', 'auto_model', 'auto_year', 'age',
                                                'total_claim_amount'])  # remove the column as it doesn't contribute to prediction.
            data.replace('?', np.nan, inplace=True) # replacing '?' with NaN values for imputation
            
            # --- FIX START: Force convert numerical columns to numbers ---
            cols_to_fix = ['months_as_customer', 'policy_deductable', 'umbrella_limit',
                           'capital-gains', 'capital-loss', 'incident_hour_of_the_day',
                           'number_of_vehicles_involved', 'bodily_injuries', 'witnesses',
                           'injury_claim', 'property_claim', 'vehicle_claim']
            
            for col in cols_to_fix:
                data[col] = pd.to_numeric(data[col], errors='coerce')
            # --- FIX END ---
            
            # check if missing values are present in the dataset
            is_null_present, cols_with_missing_values = preprocessor.is_null_present(data)

            # if missing values are there, replace them appropriately.
            if (is_null_present):
                data = preprocessor.impute_missing_values(data, cols_with_missing_values)  # missing value imputation
            
            # encode categorical data
            data = preprocessor.encode_categorical_columns(data)
            data = preprocessor.scale_numerical_columns(data)

            file_loader=file_methods.File_Operation(self.file_object,self.log_writer)
            kmeans=file_loader.load_model('KMeans')
            
            # --- FIX: Patch for old models (safety check) ---
            if not hasattr(kmeans, '_n_threads'):
                kmeans._n_threads = 1

            # --- CRITICAL FIX START: Align columns with Training Data ---
            # This fixes "Feature names must match" error by ensuring prediction columns match training columns exactly
            try:
                if hasattr(kmeans, 'feature_names_in_'):
                    model_features = kmeans.feature_names_in_
                    
                    # 1. Add missing columns (fill with 0)
                    for col in model_features:
                        if col not in data.columns:
                            data[col] = 0
                    
                    # 2. Reorder columns to match model exactly and drop extras
                    data = data[model_features]
                    self.log_writer.log(self.file_object, 'Columns aligned successfully.')
            except Exception as e:
                 self.log_writer.log(self.file_object, f'Column alignment warning: {str(e)}')
            # --- CRITICAL FIX END ---

            data.fillna(0, inplace=True) # The Safety Net for remaining NaNs
            
            clusters=kmeans.predict(data)
            data['clusters']=clusters
            clusters=data['clusters'].unique()
            predictions=[]
            for i in clusters:
                cluster_data= data[data['clusters']==i]
                cluster_data = cluster_data.drop(['clusters'],axis=1)
                model_name = file_loader.find_correct_model_file(i)
                model = file_loader.load_model(model_name)
                result=(model.predict(cluster_data))
                for res in result:
                    if res==0:
                        predictions.append('N')
                    else:
                        predictions.append('Y')

            final= pd.DataFrame(list(zip(predictions)),columns=['Predictions'])
            path="Prediction_Output_File/Predictions.csv"
            final.to_csv("Prediction_Output_File/Predictions.csv",header=True,mode='a+') #appends result to prediction file
            self.log_writer.log(self.file_object,'End of Prediction')
        except Exception as ex:
            self.log_writer.log(self.file_object, 'Error occured while running the prediction!! Error:: %s' % ex)
            raise ex
        return path