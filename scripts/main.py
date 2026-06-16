import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

st.set_page_config(page_title='House price',page_icon=':money_with_wings:')

st.title('Dataset of house pricing in india !')
st.markdown('## With predictions using lasso and ridge regression')

df = pd.read_csv('../data/houses_price.csv')

df.dropna(inplace=True,axis=0)

tab_data,tab_graphic,tab3 = st.tabs(['data','graphics','tab3'])

with tab_data:
    st.dataframe(df)

# tab para filtros
with tab_graphic:

    #Filtro de ano
    end_yearbuild_max = int(df['Build_Year'].max())
    start_yearbuild_max = int(df['Build_Year'].min())

    st.markdown('# Set two values for line graphic of price')
    year_imput1 = int(st.slider('Year build 1',min_value=start_yearbuild_max,max_value=end_yearbuild_max, value=start_yearbuild_max))
    year_imput2 = int(st.slider('Year build 2',min_value=start_yearbuild_max,max_value=end_yearbuild_max, value=start_yearbuild_max))

    with st.sidebar:
        #Filtro para localização
        st.sidebar.header('Chose your filter')

        location = st.sidebar.multiselect('Pick one location',options=df['Location'].unique())
        
        #Filtro para tipo de rua
        street_type = st.sidebar.multiselect('Pick one type of street',options=df['Street_Type'].unique())
      
        #filtro para mobiliamento
        furnish = st.sidebar.multiselect('Pick one type furnishing',options=df['Furnishing'].unique())
        
        #Filtro para tipo de propriedade
        property_Type = st.sidebar.multiselect('Pick one property type',options=df['Property_Type'].unique())

        filtered_df = df.copy()

        if location:
            filtered_df = filtered_df[filtered_df['Location'].isin(location)]
        
        if street_type:
            filtered_df = filtered_df[filtered_df['Street_Type'].isin(street_type)]
        
        if furnish:
            filtered_df = filtered_df[filtered_df['Furnishing'].isin(furnish)]

        if property_Type:
            filtered_df = filtered_df[filtered_df['Property_Type'].isin(property_Type)]
        
        if year_imput1 and year_imput2:
            filtered_df = filtered_df[(filtered_df['Build_Year'] >= year_imput1) & (df['Build_Year'] <= year_imput2)]

    df_pool_mean = filtered_df.groupby('Has_Pool',as_index=False).aggregate({'Price':'mean'})
    df_filtred_location_price = filtered_df.groupby('Location',as_index=False).aggregate({'Price':'mean'})

    col1, col2 = st.columns([0.5,0.5])

    with col1:
        st.subheader('Mean price wise has pool')
        st.bar_chart(data=df_pool_mean, x='Has_Pool',y='Price')

    with col2:
        st.subheader('Location wise price')
        fig, ax = plt.subplots()
        ax.pie(df_filtred_location_price['Price'],labels=df_filtred_location_price['Location'],autopct='%1.1f%%')
        st.pyplot(fig)

    st.subheader('Time series wise year')

    filtered_time_price = filtered_df.groupby('Build_Year',as_index=False).aggregate({'Price':'sum'})
    st.line_chart(data=filtered_time_price,x='Build_Year',y='Price')