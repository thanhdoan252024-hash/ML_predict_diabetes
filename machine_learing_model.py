import pandas as pd 
from sklearn.model_selection import train_test_split     
from sklearn.tree import DecisionTreeClassifier # Một model thuộc thuật toán classiycation  
from sklearn.preprocessing import LabelEncoder  # Dùng để mã hóa dữ liệu nhãn ban đầu thành dạng số nguyên 0 và 1 để model ML hiểu  
import matplotlib.pyplot as plt 
import seaborn as sns   
import joblib  # Thư viện hổ trợ lưu model AI có đuôi .pkl sau khi hoàn tất việc training   


# Load dataset  
df = pd.read_csv('diabetes_dataset.csv')  

print ("Show dataset" , df.head ( ))  
print ('Shape :', df.shape)  
print ("Columns :" , df.columns.tolist ( ) )  

# Encordering label : mã hóa những dữ liệu dạng chữ thành số  

lable_encor  = LabelEncoder ( ) 
df["smoking_history"]  = lable_encor.fit_transform(df["smoking_history"])  
 
# Split dataset into features ( X ) and y ( label / target )  
X  = df.drop (['gender', 'diabetes' ] , axis= 1 ) # axis = 1 có nghĩa thực viện thao tác với dữ liệu cột  
y  = df["diabetes"]

print ("Features", X.head ( ) ) 
print ('Label :' ,  y.head ( )) 



# Tách dữ liệu thành 2 tập train và test  
X_train, X_test, y_train , y_test = train_test_split ( X , y  , test_size= 0.2 ,  random_state= 42 )    

print ("Traing data fetures shape :", X_train.shape ) 
print ("Traing data label shape :", y_train.shape ) 
print ("Test data feature shape :" ,X_test.shape)  
print ("Test data feature shape :" ,y_test.shape)   


# Train model classification   

model_classification  = DecisionTreeClassifier ( ) 
model_classification.fit (X_train, y_train )  

print ("Features model learn : " , model_classification.feature_names_in_ )  


# Phân tích accurancy  

accurancy =  model_classification.score (X_test , y_test  ) # Tính tỉ lệ dự đoán chính xác trên tập test  
print ('accurancy of model :' , accurancy )  


# Tính tỉ lệ không mắc tiểu đường trong dataset  
not_sick  =   df["diabetes"].mode ()[0] # Lấy giá trị xuất hiện nhiều nhất và lấy phần tử đầu tiên  
rate_not_sick  = sum (df["diabetes"] == not_sick ) / len ( df )  # Cở sở để so sánh đánh giá hiệu suất model, trường hợp này là dự đoán toàn bộ đều không măc bệnh 
# Không cần train vẫn đạt 91 % nếu acccurancy thấp hơn ---> chứng tỏ model học chưa hiệu quả 

print ("rate of not diabites :" , rate_not_sick )


# Đọc dữ liệu từ file predict để lấy giá trị dùng model predict  

data_predict_df = pd.read_csv ('data_using_preidct.csv')  
name_df = data_predict_df['name'] 
# Mã hóa dữ liệu dạng text cho file predict 
data_predict_df =  data_predict_df.drop ('name' , axis=  1 ) 
data_predict_df['smoking_history']  =  lable_encor.fit_transform (data_predict_df['smoking_history'] )   

print ( data_predict_df.head ( 5 ) )      

# Kết quả dự đoán  
result_predict =  model_classification.predict ( data_predict_df )    
print ("Result predict from file data_using_preidct.csv ") 
# Duyệt từng kết quả dự đoán 
for name, result in zip ( name_df  , result_predict ) :   
    # Chuyển đổi kq thành dạng chữ  
    status  =  'diabities' if result == 1  else 'no diabities'
    print (f" Name : {name}, diabetes status : { status  }")   



# Thông kê số lượng người bệnh và không bệnh  
total_biabities  =  result_predict.sum ( )    
total_no_biabites  =  len ( result_predict )  - total_biabities 
 

print ("Number people of biabities :",  total_biabities)  
print ("Number people of no biabites" , total_no_biabites ) 
 

# Lưu kết quả dự đoán 

file_export  =  pd.DataFrame ( 
    { 
        "name" : name_df, 
        "diabities status " : [ 'diabities' if predict == 1 else 'no diabities'  for predict in result_predict ] # Kết quả điều kiện phải được tổ chức dưới dạng list để df lấy value  
      
        }  
     
) 
# file_export.to_csv ('D:\\Deploy-machine-learing\\result_predict.csv' ,index= False )



# Chart thể hiện thống kê số người mắc bệnh và không măc bệnh  
plt.figure ( figsize= ( 15 , 4 )  ) 
plt.title ( 'Thống kê số người được dự đoán là mắc bệnh hay không bệnh')   
chart  =  sns.barplot (  
    y =  [total_biabities , total_no_biabites ],    
    x  = ['biabities' , 'no biabites'],  
    palette= ['red' , 'blue']   

)  
plt.ylim ( ( 0 , 100 )  )
plt.bar_label  (  chart.containers[0] )
plt.xlabel ('Status of sick biabities')
plt.show ( ) 


# Lưu model đã train và bô mã hóa encorder , model được lưu sẽ có đuôi file là .pkl 

model_save =  joblib.dump ( model_classification , 'model_classificaiton.pkl')
label_encor_save  = joblib.dump ( lable_encor , "label_encorder.pkl") 


