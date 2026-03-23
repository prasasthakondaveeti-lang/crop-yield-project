function showCrop(){

document.getElementById("cropSection").style.display="block";
document.getElementById("yieldSection").style.display="none";

}

function showYield(){

document.getElementById("yieldSection").style.display="block";
document.getElementById("cropSection").style.display="none";

}


async function loadDropdowns(){

try{

const response = await fetch("/get_dropdown_data");
const data = await response.json();

const areaSelect=document.getElementById("area");
const itemSelect=document.getElementById("item");

areaSelect.innerHTML="";
itemSelect.innerHTML="";

data.areas.forEach(area=>{

const option=document.createElement("option");
option.value=area;
option.text=area;

areaSelect.appendChild(option);

});

data.items.forEach(item=>{

const option=document.createElement("option");
option.value=item;
option.text=item;

itemSelect.appendChild(option);

});

}
catch(err){

console.log("Dropdown load error:",err);

}

}


function predictCrop(){

fetch("/predict_crop",{

method:"POST",

headers:{
"Content-Type":"application/json"
},

body:JSON.stringify({

N:document.getElementById("N").value,
P:document.getElementById("P").value,
K:document.getElementById("K").value,
temperature:document.getElementById("temperature").value,
humidity:document.getElementById("humidity").value,
ph:document.getElementById("ph").value,
rainfall:document.getElementById("rainfall").value,
language:document.getElementById("languageCrop").value

})

})

.then(res=>res.json())

.then(data=>{

document.getElementById("cropResult").innerText=
"Recommended Crop: "+data.recommended_crop;

document.getElementById("cropExplanation").innerText=
data.explanation;

});

}


function predictYield(){

fetch("/predict_yield",{

method:"POST",

headers:{
"Content-Type":"application/json"
},

body:JSON.stringify({

average_rainfall:document.getElementById("average_rainfall").value,
pesticides:document.getElementById("pesticides").value,
avg_temp:document.getElementById("avg_temp").value,
area:document.getElementById("area").value,
item:document.getElementById("item").value,
language:document.getElementById("languageYield").value

})

})

.then(res=>res.json())

.then(data=>{

document.getElementById("yieldResult").innerText=
"Predicted Yield: "+data.predicted_yield;

document.getElementById("yieldExplanation").innerText=
data.explanation;

});

}


function speakText(elementId){

const text=document.getElementById(elementId).innerText;

if(!text){

alert("Run prediction first");
return;

}

fetch("/text_to_speech",{

method:"POST",

headers:{
"Content-Type":"application/json"
},

body:JSON.stringify({text:text})

})

.then(res=>res.json())

.then(data=>{

const audio=new Audio("data:audio/mp3;base64,"+data.audio);
audio.play();

});

}


window.onload=function(){

loadDropdowns();

}